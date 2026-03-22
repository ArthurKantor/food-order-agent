"""Interactive CLI entry point for the QuickBite food ordering agent."""

import asyncio
import sys

from dotenv import load_dotenv

from food_order.agent import FoodOrderAgent


async def main() -> None:
    agent = FoodOrderAgent()

    print("🍔  QuickBite Ordering Agent")
    print("Type your order below, or 'quit' to exit.\n")

    while True:
        try:
            user_input = (await asyncio.to_thread(input, "User: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            sys.exit(0)

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        response = await agent.send(user_input)
        print(f"\nAgent: {response['message']}\n")


if __name__ == "__main__":
    asyncio.run(main())
