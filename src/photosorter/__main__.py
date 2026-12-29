"""Запуск: python -m photosorter  или  photosorter"""
import argparse
import sys

from . import __version__


def build_parser():
    parser = argparse.ArgumentParser(
        prog="photosorter",
        description="Сортировка фото по папкам-категориям.")
    parser.add_argument("--root", help="папка с категориями (подпапками)")
    parser.add_argument("--inbox", help="папка с фото для сортировки "
                        "(по умолчанию - сама папка с категориями)")
    parser.add_argument("--no-neural", action="store_true",
                        help="не использовать нейросеть")
    parser.add_argument("--train", action="store_true",
                        help="дообучить нейросеть на папках --root без "
                        "графического окна")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    from . import settings

    settings.setup_logging()
    from . import mlpack

    mlpack.activate()  # до импорта torch
    if args.train:
        if not args.root:
            print("Для --train укажите --root", file=sys.stderr)
            return 2
        try:
            from . import finetune
        except ImportError as error:
            print(f"Не установлены библиотеки нейросети: {error}\n"
                  "Установите: pip install photosorter[ml]", file=sys.stderr)
            return 1
        result = finetune.train_model(args.root)
        return 0 if result else 1
    from . import gui

    gui.run(args.root, args.inbox, args.no_neural)
    return 0


if __name__ == "__main__":
    sys.exit(main())
