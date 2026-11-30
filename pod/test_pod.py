import importlib.util,json,sys,tempfile,types,unittest,subprocess
from pathlib import Path
from unittest.mock import patch,MagicMock
import engine,media,workflow,manage

class Tests(unittest.TestCase):
    def adapter(self):
        mm=types.ModuleType('comfy.model_management');mm.throw_exception_if_processing_interrupted=lambda:None
        mm.unload_all_models=MagicMock();mm.soft_empty_cache=MagicMock()
        comfy=types.ModuleType('comfy');comfy.model_management=mm
        latest=types.ModuleType('comfy_api.latest');latest.ComfyExtension=object
        latest.io=types.SimpleNamespace(ComfyNode=object);latest.ui=types.SimpleNamespace()
        latest.InputImpl=types.SimpleNamespace();latest.Types=types.SimpleNamespace()
        folder=types.ModuleType('folder_paths')
        patches={'folder_paths':folder,'comfy':comfy,'comfy.model_management':mm,'comfy_api':types.ModuleType('comfy_api'),'comfy_api.latest':latest}
        with patch.dict(sys.modules,patches):
            spec=importlib.util.spec_from_file_location('flash_adapter',Path(__file__).parent/'node.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module,mm

    def test_source_copy_keeps_original(self):
        m,_=self.adapter()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.webm';source.write_bytes(b'video fixture');job=root/'job';job.mkdir()
            m.copy_source(types.SimpleNamespace(get_stream_source=lambda:str(source)),job)
            self.assertEqual((job/'input.mp4').read_bytes(),source.read_bytes())
            (job/'input.mp4').unlink();self.assertTrue(source.exists())

    def test_cancel_terminates_runtime_group(self):
        m,mm=self.adapter();mm.throw_exception_if_processing_interrupted=MagicMock(side_effect=RuntimeError('interrupted'))
        child=MagicMock();child.poll.return_value=None
        with tempfile.TemporaryDirectory() as tmp,patch.object(m.subprocess,'Popen',return_value=child) as popen,patch.object(m,'stop_child') as stop:
            with self.assertRaisesRegex(RuntimeError,'interrupted'):m.run_engine(Path(tmp))
            stop.assert_called_once_with(child)
            env=popen.call_args.kwargs['env']
            self.assertTrue(env['PATH'].startswith('/opt/flashvsr-pod/venv/bin:'))
            self.assertEqual(env['CC'],'/usr/bin/gcc')

    def test_workflow(self):
        graph=workflow.build();nodes={n['id']:n for n in graph['nodes']}
        self.assertEqual(nodes[1]['type'],'LoadVideo');self.assertEqual(nodes[2]['type'],'FlashVSRPodTurbo')
        self.assertEqual(nodes[2]['widgets_values'][:2],['2倍','標準（速度優先）'])
        self.assertEqual(graph['links'],[[1,1,0,2,0,'VIDEO']])

    def test_actual_ffmpeg_geometry_and_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);source=d/'input.mp4';prepared=d/'prepared.mp4';out=d/'out.mp4'
            subprocess.run(['/usr/bin/ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=96x128:rate=12',
                '-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-t','1','-c:v','libx264','-c:a','aac',str(source)],check=True)
            meta=media.metadata(source,1.5);engine.prepare(source,prepared,meta);engine.finalize(prepared,source,out,meta)
            self.assertTrue(engine.verify_video(out,meta));self.assertEqual((meta['width'],meta['height']),(144,192))

    def test_fractional_fps_roundtrip(self):
        from fractions import Fraction
        for rate,rounded in [('24000/1001','23.98'),('30000/1001','29.97')]:
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp);source=d/'input.mp4';raw=d/'raw.mp4';out=d/'out.mp4'
                subprocess.run(['/usr/bin/ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=96x128:rate='+rate,
                    '-f','lavfi','-i','sine=frequency=440:sample_rate=48000','-frames:v','30','-t','2','-c:v','libx264','-c:a','aac',str(source)],check=True)
                meta=media.metadata(source,2)
                subprocess.run(['/usr/bin/ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=256x256:rate='+rounded,
                    '-frames:v','30','-c:v','libx264',str(raw)],check=True)
                engine.finalize(raw,source,out,meta)
                self.assertTrue(engine.verify_video(out,meta))
                stream=next(s for s in media.probe(out)['streams'] if s['codec_type']=='video')
                self.assertEqual(Fraction(stream['avg_frame_rate']),Fraction(rate))
                self.assertEqual(int(stream['nb_frames']),30)

    def test_fractional_scale_sizes(self):
        m,_=self.adapter()
        self.assertEqual(m.SCALES['1.5倍'],1.5)
        self.assertEqual(media.scaled_dimensions(1280,720,1.5),(1920,1080))
        for w,h in [(1279,719),(97,129),(1280,720)]:
            ow,oh=media.scaled_dimensions(w,h,1.5)
            self.assertEqual(ow%2,0);self.assertEqual(oh%2,0)
            self.assertLessEqual(abs(ow-w*1.5),1);self.assertLessEqual(abs(oh-h*1.5),1)
        for scale in (True,1,0,-1,float('nan'),float('inf'),'1.5'):
            with self.assertRaises(ValueError):media.scaled_dimensions(1280,720,scale)

    def test_fractional_scale_full_hd_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'hd.mp4'
            subprocess.run(['/usr/bin/ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=1280x720:rate=24',
                '-frames:v','2','-c:v','libx264','-preset','ultrafast',str(source)],check=True)
            meta=media.metadata(source,1.5)
            self.assertEqual((meta['width'],meta['height']),(1920,1080))
            self.assertEqual((meta['model_width'],meta['model_height']),(1920,1152))
            self.assertEqual(media.metadata(source,3)['width'],3840)
            with self.assertRaises(ValueError):media.metadata(source,4)

    def test_4k_geometry_and_large_workspace(self):
        for w,h,scale,expected in [(1280,720,3,(3840,2160,3840,2176)),
          (1920,1080,2,(3840,2160,3840,2176)),(2560,1440,1.5,(3840,2160,3840,2176)),
          (1080,1920,2,(2160,3840,2176,3840))]:
            self.assertEqual(media.output_geometry(w,h,scale),expected)
        for w,h,scale in [(1920,1080,3),(1536,1536,2)]:
            with self.assertRaises(ValueError):media.output_geometry(w,h,scale)
        config=types.SimpleNamespace(stream_ffn_chunk_tokens=None,decoder=types.SimpleNamespace(tiny_decoder_parallel_mode='auto'))
        engine.configure_memory(config,{'model_width':3840,'model_height':2176})
        self.assertEqual(config.stream_ffn_chunk_tokens,32768)
        self.assertEqual(config.decoder.tiny_decoder_parallel_mode,'serial')
        self.assertEqual(self.adapter()[0].SCALES['3倍'],3)

    def test_five_minute_packet_timeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'five-minutes.mp4'
            subprocess.run(['/usr/bin/ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=64x64:rate=60',
                '-t','300','-c:v','libx264','-preset','ultrafast',str(source)],check=True)
            meta=media.metadata(source,1.5)
            self.assertEqual(meta['frames'],18000)
            self.assertEqual(meta['duration_seconds'],300)
            with patch.object(media,'probe',return_value={'streams':[{'codec_type':'video','width':64,'height':64,'duration':'301','avg_frame_rate':'60/1'}]}):
                with self.assertRaisesRegex(ValueError,'300 seconds'):media.metadata(source,1.5)

    def test_configurable_timeout_and_disk_guard(self):
        m,mm=self.adapter();child=MagicMock();child.poll.return_value=None
        with tempfile.TemporaryDirectory() as tmp,patch.object(m.subprocess,'Popen',return_value=child) as popen,patch.object(m,'stop_child') as stop,patch.object(m.time,'monotonic',side_effect=[0,7201]):
            with self.assertRaisesRegex(TimeoutError,'120minutes'):m.run_engine(Path(tmp))
            stop.assert_called_once_with(child)
            self.assertEqual(popen.call_args.kwargs['env']['FLASHVSR_TIMEOUT_SECONDS'],'7200')
        with tempfile.TemporaryDirectory() as tmp,patch.object(m.subprocess,'Popen',return_value=child),patch.object(m,'stop_child') as stop,patch.object(m.shutil,'disk_usage',return_value=types.SimpleNamespace(free=0)):
            with self.assertRaisesRegex(RuntimeError,'2GiB'):m.run_engine(Path(tmp))
            stop.assert_called_once_with(child)
        for bad in (0,721,True):
            with self.assertRaises(ValueError):m.run_engine(Path('/unused'),bad)

    def test_local_model_path_and_versions(self):
        self.assertEqual(engine.ROOT,Path(__file__).parent/'FlashVSR_Plus')
        self.assertEqual(engine.UPSTREAM_REVISION,'b515ffc6dba57fdc9ad84c66cadd87d05f27590a')
        text=(Path(__file__).parent/'install.sh').read_text()
        self.assertNotIn('runpod==',text)
        self.assertIn('torch==2.7.1',text);self.assertIn('--index-url https://download.pytorch.org/whl/cu128',text)
        self.assertIn('build-essential',text)

    def test_restart_auth_boundary(self):
        with patch.object(manage,'is_runpod_template',return_value=True):
            self.assertEqual(manage.connection_config(8188),(18188,'127.0.0.1',True))
        with patch.object(manage.urllib.request,'urlopen',return_value=MagicMock()):
            with self.assertRaisesRegex(RuntimeError,'bypass'):manage.check_proxy(8188)

    def test_embedded_scripts_compile(self):
        text=(Path(__file__).parent/'install.sh').read_text()
        markers=['PREFLIGHT','COMPILER','FLASH_EMBED_ENGINE_PY','FLASH_EMBED_MEDIA_PY','FLASH_EMBED_DOWNLOAD_MODELS_PY','FLASH_EMBED_NODE_PY','FLASH_EMBED_WORKFLOW_PY','FLASH_EMBED_MANAGE_PY','FLASH_EMBED_SETUP_PY']
        for marker in markers:
            code=text.split("<<'"+marker+"'\n",1)[1].split('\n'+marker+'\n',1)[0]
            compile(code,'embedded-'+marker,'exec')

if __name__=='__main__':unittest.main()
