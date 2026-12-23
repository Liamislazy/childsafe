"""A simulated phone in the browser, for testing the alerts to parents (docs/phone_alerts.md).

  .venv\\Scripts\\python scripts\\phone_sim.py            then open http://127.0.0.1:8010/sim
  .venv\\Scripts\\python scripts\\web_demo.py --phone-sim  the same phone, fed by the real camera demo
"""
import argparse
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from childsafe.web.phone_sim import create_sim, hurry  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--port', type=int, default=8010)
    ap.add_argument('--fast', action='store_true', help='remind after 10 s and report a lost laptop after 12 s')
    args = ap.parse_args()
    service, _ = create_sim(args.port)
    if args.fast:
        hurry(service)
    print(f'simulated phone: http://127.0.0.1:{args.port}/sim', flush=True)
    uvicorn.run(service.app, host='127.0.0.1', port=args.port, log_level='warning')
