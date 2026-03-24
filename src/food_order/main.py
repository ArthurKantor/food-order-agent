import argparse
import asyncio
import logging

from food_order.agent import FoodOrderAgent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QuickBite food ordering agent.")
    parser.add_argument(
        "--speech", action="store_true", help="Speak responses aloud via TTS."
    )
    parser.add_argument(
        "--verbose",
        "-v",
        nargs="?",
        const="DEBUG",
        metavar="LEVEL",
        help="Enable logging. LEVEL is a name (DEBUG, INFO, WARNING) or integer (default: DEBUG).",
    )
    return parser.parse_args()


async def main() -> None:
    args = _parse_args()

    if args.verbose is not None:
        try:
            level = int(args.verbose)
        except ValueError:
            level = getattr(logging, args.verbose.upper(), logging.DEBUG)
        logging.root.setLevel(level)
    else:
        logging.disable(logging.CRITICAL)

    agent = FoodOrderAgent()

    if args.speech:
        await agent.speech_loop()
    else:
        await agent.text_loop()


if __name__ == "__main__":
    asyncio.run(main())
