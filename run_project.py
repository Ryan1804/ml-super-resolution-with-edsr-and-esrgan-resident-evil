"""Optional command line entry point: each invocation releases the GPU on exit."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('benchmark-edsr','benchmark-esrgan','train-edsr','train-esrgan',
                        'evaluate','benchmark-final','generate-final','plot-final'))
    parser.add_argument('--gpu', type=int, default=0, help='CUDA device index (default 0)')
    parser.add_argument('--resume', action='store_true', help='Resume the same training run')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--precision', choices=('default','fp32','amp'), default='default')
    parser.add_argument('--partial', action='store_true', help='Explicit ESRGAN-only fallback; benchmark first')
    parser.add_argument('--test-only', action='store_true', help='Only test images for final generation')
    parser.add_argument('--padding', type=int, default=32)
    args = parser.parse_args()
    if args.gpu < 0 or args.padding < 0 or args.batch_size < 1:
        parser.error('GPU/padding must be nonnegative; batch size must be positive.')
    from src.config import resolve_device
    if args.action == 'plot-final':
        from src.experiments import plot_final
        plot_final()
        return
    device = resolve_device(f'cuda:{args.gpu}')
    if args.action in ('benchmark-edsr','benchmark-esrgan','train-edsr','train-esrgan'):
        from src.training import run_training
        operation, kind = args.action.split('-')
        amp = args.precision == 'amp' or (args.precision == 'default' and kind == 'esrgan')
        if args.resume and operation == 'benchmark': parser.error('--resume is only for training')
        print(run_training(kind, batch_size=args.batch_size, amp=amp, partial=args.partial,
                           resume=args.resume, benchmark=operation=='benchmark', device=device))
    else:
        from src.experiments import evaluate, benchmark_final, generate_final
        if args.action == 'evaluate': print(evaluate(device=device))
        elif args.action == 'benchmark-final': print(benchmark_final(device=device,padding=args.padding))
        else: print(generate_final(device=device,test_only=args.test_only,padding=args.padding))

if __name__ == '__main__':
    main()
