"""Portable entry point for local or reverse-proxied academic demo."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / 'models' / 'member5' / 'normal_model.npz'


def configure(model_path=None):
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('OPENCV_IO_MAX_IMAGE_PIXELS', '30000000')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    chosen = Path(model_path or os.environ.get('SMARTPART_V6_MODEL') or DEFAULT_MODEL).expanduser().resolve()
    if not chosen.is_file():
        raise FileNotFoundError(f'Model missing: {chosen}. Run prepare_member5.ps1 or transfer an authorized model.')
    os.environ['SMARTPART_V6_MODEL'] = str(chosen)
    from member5_v6 import load_model
    load_model(chosen)
    from pipeline import REFERENCE_PATH
    if not REFERENCE_PATH.is_file():
        raise FileNotFoundError(f'Reference missing: {REFERENCE_PATH}')
    from web.app import app
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', action='store_true', help='Waitress, loopback only; use HTTPS reverse proxy')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--model', type=Path)
    args=parser.parse_args()
    if not 1<=args.port<=65535: parser.error('Invalid port')
    app=configure(args.model)
    print(f'Smart Part V6 | model validated | http://127.0.0.1:{args.port}',flush=True)
    if args.production:
        from waitress import serve
        import cv2
        cv2.setNumThreads(1)
        # Single process keeps mesh job IDs valid across API calls. Two threads
        # provide bounded concurrency; use reverse proxy limits too.
        serve(app,host='127.0.0.1',port=args.port,threads=2,connection_limit=32,channel_timeout=120,max_request_body_size=12*1024*1024)
    else:
        app.run(host='127.0.0.1',port=args.port,debug=False,use_reloader=False)

if __name__=='__main__': main()
