"""
Logger
======
Rich-formatted logging with colored terminal output and agent activity tracking.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

# Custom theme for agent logs
_theme = Theme({
    "agent.planner": "bold cyan",
    "agent.search": "bold green",
    "agent.paper": "bold blue",
    "agent.pdf": "bold magenta",
    "agent.rag": "bold yellow",
    "agent.fact_checker": "bold red",
    "agent.citation": "bold white",
    "agent.writer": "bold bright_green",
    "agent.supervisor": "bold bright_yellow",
    "agent.reviewer": "bold bright_red",
    "status.success": "bold green",
    "status.error": "bold red",
    "status.warning": "bold yellow",
    "status.info": "bold blue",
})

console = Console(theme=_theme)

# Agent emoji mapping for visual clarity
AGENT_EMOJIS = {
    "supervisor": "[S]",
    "planner": "[P]",
    "web_search": "[W]",
    "paper_search": "[A]",
    "pdf_reader": "[D]",
    "rag": "[R]",
    "fact_checker": "[F]",
    "citation": "[C]",
    "writer": "[W]",
    "reviewer": "[V]",
}


def get_logger(name: str = "research_assistant") -> logging.Logger:
    """
    Get a Rich-formatted logger instance.

    Args:
        name: Logger name (typically the module name).

    Returns:
        Configured logger with Rich handler.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = RichHandler(
            console=console,
            show_time=True,
            show_path=False,
            rich_tracebacks=True,
            tracebacks_show_locals=True,
            markup=True,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    return logger


def log_agent_activity(
    agent_name: str,
    action: str,
    status: str = "info",
    details: str = "",
    duration: float | None = None,
) -> dict:
    """
    Log agent activity with rich formatting and return a log entry dict.

    Args:
        agent_name: Name of the agent.
        action: What the agent is doing.
        status: started, completed, error, or info.
        details: Additional details.
        duration: Execution time in seconds.

    Returns:
        Dictionary log entry for state tracking.
    """
    logger = get_logger()
    emoji = AGENT_EMOJIS.get(agent_name, "[BOT]")
    timestamp = datetime.now().isoformat()

    duration_str = f" ({duration:.2f}s)" if duration is not None else ""

    if status == "started":
        logger.info(f"{emoji} [agent.{agent_name}]{agent_name}[/] -> {action}")
    elif status == "completed":
        logger.info(
            f"{emoji} [agent.{agent_name}]{agent_name}[/] [OK] {action}{duration_str}"
        )
    elif status == "error":
        logger.error(
            f"{emoji} [agent.{agent_name}]{agent_name}[/] [ERR] {action}: {details}"
        )
    else:
        logger.info(f"{emoji} [agent.{agent_name}]{agent_name}[/] [INFO] {action}")

    return {
        "agent_name": agent_name,
        "action": action,
        "timestamp": timestamp,
        "status": status,
        "details": details,
        "duration_seconds": duration or 0.0,
    }
