"""Agent activity logger for tracking what each agent is doing."""

import logging
import time
from datetime import datetime
from typing import Dict, Any, Optional
from contextlib import contextmanager

from .tracing import get_current_trace


class AgentLogger:
    """Logger for agent activities."""

    def __init__(
        self,
        agent_name: str,
        log_level: str = "INFO",
        enable_file_logging: bool = True,
        log_dir: str = "agent_logs"
    ):
        self.agent_name = agent_name
        self.logger = logging.getLogger(f"agent.{agent_name}")
        self.logger.setLevel(getattr(logging, log_level))

        # Avoid handler accumulation on repeated init
        if not self.logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(
                logging.Formatter(
                    f'%(asctime)s - [{agent_name}] - %(levelname)s - %(message)s'
                )
            )
            self.logger.addHandler(console_handler)

            # File handler
            if enable_file_logging:
                from pathlib import Path
                log_path = Path(log_dir)
                log_path.mkdir(exist_ok=True)
                file_handler = logging.FileHandler(
                    log_path / f"{agent_name}_{datetime.now().strftime('%Y%m%d')}.log"
                )
                file_handler.setFormatter(
                    logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
                )
                self.logger.addHandler(file_handler)

    def _trace_prefix(self) -> str:
        """Return a [trace_id] prefix if a trace is active, else empty."""
        ctx = get_current_trace()
        if ctx:
            return f"[{ctx.trace_id[:12]}] "
        return ""

    def log_task_start(self, task: Dict[str, Any], task_id: Optional[str] = None):
        task_id = task_id or f"task_{int(time.time())}"
        self.logger.info(f"{self._trace_prefix()}Task started: {task_id}")
        self.logger.debug(f"Task details: {self._sanitize_task(task)}")
        return task_id

    def log_task_complete(self, task_id: str, result: Any, duration_ms: float):
        self.logger.info(
            f"{self._trace_prefix()}Task completed: {task_id} | Duration: {duration_ms:.2f}ms"
        )
        self.logger.debug(f"Result: {self._sanitize_result(result)}")

    def log_task_error(self, task_id: str, error: str, duration_ms: float):
        self.logger.error(
            f"{self._trace_prefix()}Task failed: {task_id} | Error: {error} | Duration: {duration_ms:.2f}ms"
        )

    def log_agent_action(self, action: str, details: Optional[Dict[str, Any]] = None):
        message = f"{self._trace_prefix()}Action: {action}"
        if details:
            message += f" | Details: {self._sanitize_details(details)}"
        self.logger.info(message)

    def log_sub_agent_call(
        self,
        sub_agent_name: str,
        task: Dict[str, Any],
        protocol: str = "local"
    ):
        self.logger.info(
            f"{self._trace_prefix()}Calling sub-agent: {sub_agent_name} via {protocol}"
        )
        self.logger.debug(f"Sub-agent task: {self._sanitize_task(task)}")

    def log_sub_agent_response(
        self,
        sub_agent_name: str,
        success: bool,
        duration_ms: float
    ):
        status = "success" if success else "failed"
        self.logger.info(
            f"{self._trace_prefix()}Sub-agent response: {sub_agent_name} | Status: {status} | "
            f"Duration: {duration_ms:.2f}ms"
        )

    @contextmanager
    def task_context(self, task: Dict[str, Any], task_id: Optional[str] = None):
        start_time = time.time()
        task_id = self.log_task_start(task, task_id)
        try:
            yield task_id
            duration_ms = (time.time() - start_time) * 1000
            self.log_task_complete(task_id, None, duration_ms)
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            self.log_task_error(task_id, str(e), duration_ms)
            raise

    def _sanitize_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = task.copy()
        if "text" in sanitized and len(str(sanitized["text"])) > 500:
            sanitized["text"] = f"{sanitized['text'][:500]}... (truncated)"
        if "image_urls" in sanitized:
            sanitized["image_url_count"] = len(sanitized["image_urls"])
            sanitized.pop("image_urls", None)
        return sanitized

    def _sanitize_result(self, result: Any) -> str:
        if isinstance(result, dict):
            result_str = str(result)
            if len(result_str) > 1000:
                return f"{result_str[:1000]}... (truncated)"
            return result_str
        return str(result)[:500] if result else "None"

    def _sanitize_details(self, details: Dict[str, Any]) -> str:
        return str(self._sanitize_task(details))
