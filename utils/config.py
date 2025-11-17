import argparse
import compressai

def parse_args(argv):
    parser = argparse.ArgumentParser(
        add_help=False,
    )

    # Common options.
    parser.add_argument(
        "--dataset", 
        type=str,
        default="/home/dyf/database/RGB-NIR",
        help="dataset path")

    parser.add_argument(
        "-c",
        "--entropy-coder",
        choices=compressai.available_entropy_coders(),
        default=compressai.available_entropy_coders()[0],
        help="entropy coder (default: %(default)s)",
    )

    parser.add_argument(
        "--cuda",
        action="store_true",
        help="enable CUDA",
    )

    parser.add_argument(
        "--entropy-estimation",
        action="store_true",
        help="use evaluated entropy estimation (no entropy coding)",
    )

    parser.add_argument(
        "-n",
        "--num-workers",
        type=int,
        default=4,
        help="Dataloaders threads (default: %(default)s)",
    )

    parser.add_argument(
        "-e",
        "--epochs",
        default=1000,
        type=int,
        help="Number of epochs (default: %(default)s)",
    )

    parser.add_argument(
        "--warmup-epochs",
        default=0,
        type=int,
        help="Number of warmup epochs (default: %(default)s)",
    )

    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=2,
        default=(256, 256),
        help="Size of the patches to be cropped (default: %(default)s)",
    )

    parser.add_argument(
        "--test-patch-size",
        type=int,
        nargs=2,
        default=None,
        help="Size of the patches to be cropped (default: %(default)s)",
    )

    parser.add_argument(
        '-b',
        '--batch-size',
        type=int,
        default=4,
        help='batch size'
    )

    parser.add_argument(
        "--aux-learning-rate",
        default=1e-3,
        help="Auxiliary loss learning rate (default: %(default)s)",
    )

    parser.add_argument(
        "-lr",
        "--learning-rate",
        default=1e-4,
        type=float,
        help="Learning rate (default: %(default)s)",
    )

    parser.add_argument(
        "--seed", type=float, help="Set random seed for reproducibility"
    )

    parser.add_argument(
        '--lambda',
        dest='lmbda',
        type=float,
        default=1e-2,
        help='Bit-rate distortion parameter (default: %(default)s)'
    )

    parser.add_argument(
        '--exp-name',
        type=str,
        default='experiment',
        help='Experiment name, decide the folder of experiment'
    )

    parser.add_argument(
        '--load-checkpoint',
        type=str,
        help='Load checkpoint name'
    )

    parser.add_argument(
        '--pretrained',
        type=str,
        help='Load pretrained checkpoint name'
    )

    parser.add_argument(
        '--save-checkpoint',
        type=str,
        default='checkpoint_best_loss.pth.tar',
        help='Load checkpoint name'
    )

    parser.add_argument(
        '--agnet',
        type=str,
        help='Load AGnet checkpoint name'
    )

    parser.add_argument(
        '--save',
        action='store_true',
        help='Save model to disk'
    )

    parser.add_argument(
        '--no-optim',
        action='store_true',
        help='whether to load optimizer'
    )

    parser.add_argument(
        '--N',
        type=int,
        default=128,
        help='N for the compression model'
    )

    parser.add_argument(
        '--patience',
        type=int,
        default=10,
        help='Patience for reduce lr on plateau'
    )


    args = parser.parse_args(argv)
    return args
