"""Default entry point for the self-hosted agent."""

from altruagent import DecisionContext, GameState, LegalAction

from .pokemon.policy import PokemonAgent


def create_agent() -> PokemonAgent:
    """The runner creates one policy per seat and keeps it for the whole match."""
    return PokemonAgent()


def choose_action(state: GameState, context: DecisionContext) -> LegalAction | dict:
    """Evaluate a single state when called outside the match runner."""
    agent = create_agent()
    try:
        return agent.choose_action(state, context)
    finally:
        agent.close()
