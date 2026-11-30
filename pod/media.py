"""FFmpeg metadata validation shared by CPU checks and the GPU child."""
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess

MAX_DURATION = 300
MAX_FRAMES = 18000


def probe(path):
    r = subprocess.run(['/usr/bin/ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe',
        '-show_streams', '-show_format', '-of', 'json', str(path)],
        capture_output=True, text=True, timeout=30, check=True)
    return json.loads(r.stdout)


def scaled_dimensions(width,height,scale):
    if type(scale) not in (int,float) or not math.isfinite(scale) or scale not in (1.5,2,3,4):
        raise ValueError('scale must be 1.5, 2, 3 or 4')
    # yuv420p requires even dimensions. Keep fractional-scale rounding within1px.
    return max(2,2*round(width*scale/2)),max(2,2*round(height*scale/2))


def output_geometry(width,height,scale):
    ow,oh=scaled_dimensions(width,height,scale)
    if max(ow,oh)>3840 or ow*oh>3840*2160:
        raise ValueError('Output exceeds4K area or3840px per edge; choose a lower scale')
    # Internal padding is model workspace, not the exported frame size.
    # UHD2160px needs2176px internally and is cropped back after inference.
    return ow,oh,((ow+127)//128)*128,((oh+127)//128)*128


def metadata(path, scale):
    p = probe(path)
    videos = [s for s in p['streams'] if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')]
    if len(videos) != 1:
        raise ValueError('Input must have exactly one video stream')
    v = videos[0]
    if v.get('pix_fmt', '').startswith(('yuv420p10', 'yuv422p10', 'yuv444p10')) or v.get('color_transfer') in ('smpte2084', 'arib-std-b67'):
        raise ValueError('This first version accepts SDR 8-bit video; HDR is not supported')
    if v.get('sample_aspect_ratio', '1:1') not in ('1:1', '0:1', 'N/A'):
        raise ValueError('Anamorphic video is not supported; export square pixels')
    width, height = int(v['width']), int(v['height'])
    rotation = next((float(s['rotation']) for s in v.get('side_data_list', []) if 'rotation' in s), 0) % 360
    if rotation not in (0, 90, 180, 270):
        raise ValueError('Unsupported video rotation')
    if rotation in (90, 270):
        width, height = height, width
    duration = float(v.get('duration') or p.get('format', {}).get('duration') or 0)
    try:
        fps = Fraction(v.get('avg_frame_rate', '0/1'))
    except (ValueError, ZeroDivisionError):
        raise ValueError('Invalid video frame rate')
    if not math.isfinite(duration) or not 0 < duration <= MAX_DURATION+.1 or not 1 <= fps <= 60:
        raise ValueError('Input must be at most 300 seconds and 1-60 fps')
    if min(width, height) < 64 or max(width, height) > 3840 or width * height > 3840 * 2160:
        raise ValueError('Input dimensions must be 64-3840px, with area <= 3840x2160')
    ow,oh,mw,mh=output_geometry(width,height,scale)
    # Long inputs use demuxed packet timestamps, avoiding an entire extra
    # software decode before GPU inference. B-frame packets are sorted by PTS.
    if duration>30:
        r=subprocess.run(['/usr/bin/ffprobe','-v','error','-protocol_whitelist','file,pipe',
            '-select_streams','v:0','-read_intervals','%+#'+str(MAX_FRAMES+1),
            '-show_entries','packet=pts_time','-of','json',str(path)],
            capture_output=True,text=True,timeout=180,check=True)
        packets=json.loads(r.stdout).get('packets',[])
        times=sorted(float(packet['pts_time']) for packet in packets)
        declared=int(v.get('nb_frames') or 0) if str(v.get('nb_frames','')).isdigit() else 0
        if declared and declared!=len(times):raise ValueError('Unsupported packet/frame mapping')
    else:
        r=subprocess.run(['/usr/bin/ffprobe','-v','error','-protocol_whitelist','file,pipe',
            '-select_streams','v:0','-read_intervals','%+#'+str(MAX_FRAMES+1),
            '-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)],
            capture_output=True,text=True,timeout=90,check=True)
        frames=json.loads(r.stdout).get('frames',[])
        times=[float(frame['best_effort_timestamp_time']) for frame in frames]
    if not 2<=len(times)<=MAX_FRAMES or len(times)/float(fps)>MAX_DURATION+.1:
        raise ValueError('Input must contain2-18000 frames and be at most5minutes')
    if any(not math.isfinite(t) for t in times):
        raise ValueError('Invalid video timestamps')
    if any(abs((b-a)-float(1/fps)) > max(.002, float(1/fps)*.05) for a,b in zip(times,times[1:])):
        raise ValueError('Variable-frame-rate input is unsupported; export constant frame rate')
    return {'input_width': width, 'input_height': height, 'width': ow, 'height': oh,
            'fps_fraction': str(fps), 'fps': float(fps), 'frames': len(times),
            'duration_seconds': float(len(times)/fps),
            'model_width': mw, 'model_height': mh, 'rotation': rotation,
            'has_audio': any(s.get('codec_type') == 'audio' for s in p['streams'])}
