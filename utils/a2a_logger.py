"""A2A Communication Logger for tracking agent-to-agent communications."""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict

from .tracing import get_current_trace


@dataclass
class A2ACommunicationLog:
    """Log entry for A2A communication."""
    timestamp: str
    source_agent: str
    target_agent: str
    communication_type: str  # 'request', 'response', 'error'
    protocol: str  # 'local', 'a2a_http', 'a2a_grpc'
    request_id: Optional[str] = None
    task: Optional[Dict[str, Any]] = None
    response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    trace_id: Optional[str] = None
    span_id: Optional[str] = None


class A2ALogger:
    """Logger for A2A communications."""
    
    def __init__(
        self,
        log_dir: str = "a2a_logs",
        enable_console: bool = True,
        log_level: str = "INFO"
    ):
        """
        Initialize A2A Logger.
        
        Args:
            log_dir: Directory to store log files
            enable_console: Whether to log to console
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.enable_console = enable_console
        self.communications: List[A2ACommunicationLog] = []
        
        # Set up file logger
        log_file = self.log_dir / f"a2a_{datetime.now().strftime('%Y%m%d')}.log"
        self.file_logger = logging.getLogger("a2a_file")
        self.file_logger.setLevel(getattr(logging, log_level))
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
        self.file_logger.addHandler(file_handler)
        
        # Set up console logger
        if enable_console:
            self.console_logger = logging.getLogger("a2a_console")
            self.console_logger.setLevel(getattr(logging, log_level))
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(
                logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            )
            self.console_logger.addHandler(console_handler)
    
    def log_communication(
        self,
        source_agent: str,
        target_agent: str,
        communication_type: str,
        protocol: str = "local",
        request_id: Optional[str] = None,
        task: Optional[Dict[str, Any]] = None,
        response: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        duration_ms: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Log an A2A communication event.
        
        Args:
            source_agent: Agent initiating the communication
            target_agent: Agent receiving the communication
            communication_type: Type of communication ('request', 'response', 'error')
            protocol: Communication protocol ('local', 'a2a_http', 'a2a_grpc')
            request_id: Unique request identifier
            task: Task data sent
            response: Response data received
            error: Error message if any
            duration_ms: Duration of communication in milliseconds
            metadata: Additional metadata
        """
        # Auto-populate trace context
        trace_ctx = get_current_trace()
        log_entry = A2ACommunicationLog(
            timestamp=datetime.now().isoformat(),
            source_agent=source_agent,
            target_agent=target_agent,
            communication_type=communication_type,
            protocol=protocol,
            request_id=request_id,
            task=task,
            response=response,
            error=error,
            duration_ms=duration_ms,
            metadata=metadata or {},
            trace_id=trace_ctx.trace_id if trace_ctx else None,
            span_id=trace_ctx.span_id if trace_ctx else None,
        )
        
        self.communications.append(log_entry)
        
        # Log to file
        log_message = self._format_log_message(log_entry)
        self.file_logger.info(log_message)
        
        # Log to console if enabled
        if self.enable_console:
            self.console_logger.info(log_message)
    
    def _format_log_message(self, log_entry: A2ACommunicationLog) -> str:
        """Format log entry as string."""
        comm_type = log_entry.communication_type
        parts = [
            f"[{log_entry.protocol.upper()}]",
            f"{log_entry.source_agent} -> {log_entry.target_agent}",
            f"({comm_type})"
        ]

        if log_entry.request_id:
            parts.append(f"ID: {log_entry.request_id[:8]}")

        if log_entry.duration_ms:
            parts.append(f"Duration: {log_entry.duration_ms:.0f}ms")

        if log_entry.error:
            parts.append(f"ERROR: {log_entry.error}")

        # Discovery responses
        if comm_type == "discovery_response" and log_entry.response:
            agent_name = log_entry.response.get("agent_name", "?")
            skills = log_entry.response.get("skills", [])
            parts.append(f"Agent: {agent_name}")
            if skills:
                parts.append(f"Skills: {', '.join(str(s) for s in skills[:5])}")

        # Request/response summaries
        if comm_type == "request" and log_entry.task:
            summary = log_entry.task.get("payload_summary", "")
            method = log_entry.task.get("method", "")
            if method:
                parts.append(f"Method: {method}")
            if summary:
                parts.append(f"Payload: {summary[:80]}")

        if comm_type == "response" and log_entry.response:
            status = log_entry.response.get("status", "?")
            task_id = log_entry.response.get("task_id", "")
            artifact = log_entry.response.get("artifact_summary", "")
            parts.append(f"Status: {status}")
            if task_id:
                parts.append(f"Task: {task_id[:8]}")
            if artifact and artifact != "none":
                parts.append(f"Artifact: {artifact[:60]}")

        return " | ".join(parts)
    
    def export_communications(self, filepath: Optional[str] = None) -> str:
        """
        Export all communications to JSON file.
        
        Args:
            filepath: Optional filepath, defaults to timestamped file
            
        Returns:
            Path to exported file
        """
        if filepath is None:
            filepath = self.log_dir / f"a2a_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            "export_timestamp": datetime.now().isoformat(),
            "total_communications": len(self.communications),
            "communications": [asdict(comm) for comm in self.communications]
        }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        return str(filepath)
    
    def get_trace_flow(self) -> str:
        """Generate a detailed A2A trace flow of the agent pipeline."""
        if not self.communications:
            return "No communications recorded."

        lines = []

        # Show trace ID
        trace_ids = {c.trace_id for c in self.communications if c.trace_id}
        if trace_ids:
            lines.append(f"Trace ID: {list(trace_ids)[0]}")
        lines.append("-" * 70)

        sorted_comms = sorted(self.communications, key=lambda c: c.timestamp)

        # Index by request_id for pairing
        by_rid: Dict[str, List[A2ACommunicationLog]] = {}
        for comm in sorted_comms:
            rid = comm.request_id or "unknown"
            by_rid.setdefault(rid, []).append(comm)

        # Detect parallel request groups
        parallel_groups: List[List[str]] = []
        current_group: List[A2ACommunicationLog] = []
        for comm in sorted_comms:
            if comm.communication_type in ("request", "discovery"):
                current_group.append(comm)
            elif comm.communication_type in ("response", "error", "discovery_response", "discovery_error"):
                if len(current_group) > 1:
                    parallel_groups.append([c.target_agent for c in current_group])
                current_group = []

        # Build trace
        step = 1
        seen_ids: set = set()
        total_duration = 0.0
        discovery_count = 0
        request_count = 0

        for comm in sorted_comms:
            rid = comm.request_id or "unknown"
            if rid in seen_ids:
                continue

            # ---- DISCOVERY events ----
            if comm.communication_type == "discovery":
                seen_ids.add(rid)
                discovery_count += 1
                resp = None
                for c in by_rid.get(rid, []):
                    if c.communication_type in ("discovery_response", "discovery_error"):
                        resp = c
                        break

                lines.append(f"  Step {step}: DISCOVER {comm.source_agent} -> {comm.target_agent}")
                lines.append(f"         GET /.well-known/agent.json")

                if resp and resp.communication_type == "discovery_response":
                    duration_str = f"{resp.duration_ms:.0f}ms" if resp.duration_ms else "?"
                    if resp.duration_ms:
                        total_duration += resp.duration_ms
                    agent_name = (resp.response or {}).get("agent_name", "?")
                    version = (resp.response or {}).get("version", "?")
                    skills = (resp.response or {}).get("skills", [])
                    lines.append(f"         Found: {agent_name} v{version}")
                    if skills:
                        lines.append(f"         Skills: {', '.join(str(s) for s in skills)}")
                    lines.append(f"         Latency: {duration_str}")
                elif resp and resp.communication_type == "discovery_error":
                    duration_str = f"{resp.duration_ms:.0f}ms" if resp.duration_ms else "?"
                    lines.append(f"         ERROR: {resp.error}")
                    lines.append(f"         Latency: {duration_str}")
                else:
                    lines.append(f"         (no response recorded)")

                lines.append("")
                step += 1
                continue

            # ---- REQUEST/RESPONSE events ----
            if comm.communication_type != "request":
                continue

            seen_ids.add(rid)
            request_count += 1

            # Find matching response
            resp = None
            for c in by_rid.get(rid, []):
                if c.communication_type in ("response", "error"):
                    resp = c
                    break

            target = comm.target_agent
            protocol = comm.protocol.upper()

            # Check parallel
            parallel_with = []
            for group in parallel_groups:
                if target in group:
                    parallel_with = [a for a in group if a != target]
                    break

            parallel_tag = ""
            if parallel_with:
                parallel_tag = f"  [PARALLEL with {', '.join(parallel_with)}]"

            # Step header
            lines.append(f"  Step {step}: {comm.source_agent} -> {target}")
            lines.append(
                f"         Protocol: {protocol} | Span: {comm.span_id[:8] if comm.span_id else 'n/a'}"
                f"{parallel_tag}"
            )

            # Request payload summary
            if comm.task:
                # If task has payload_summary (from A2A client), use it directly
                if "payload_summary" in comm.task:
                    method = comm.task.get("method", "execute")
                    summary = comm.task["payload_summary"]
                    lines.append(f"         Method: {method}")
                    lines.append(f"         Payload: {summary}")
                    if "url" in comm.task:
                        lines.append(f"         URL: {comm.task['url']}")
                else:
                    # Local protocol — summarize from task keys
                    summary_parts = []
                    if "text" in comm.task:
                        text_val = comm.task["text"]
                        tlen = len(text_val) if isinstance(text_val, str) else "?"
                        summary_parts.append(f"text({tlen} chars)")
                    if "image_urls" in comm.task:
                        summary_parts.append(f"images({len(comm.task['image_urls'])})")
                    if "url" in comm.task:
                        summary_parts.append(f"url={comm.task['url']}")
                    if "agent_results" in comm.task:
                        ar_keys = list(comm.task["agent_results"].keys())
                        summary_parts.append(f"agent_results=[{', '.join(ar_keys)}]")
                    if "content_sample" in comm.task:
                        clen = len(comm.task["content_sample"]) if isinstance(comm.task["content_sample"], str) else "?"
                        summary_parts.append(f"content_sample({clen} chars)")
                    if summary_parts:
                        lines.append(f"         Payload: {', '.join(summary_parts)}")
                    else:
                        lines.append(f"         Payload: keys={list(comm.task.keys())}")

            # Response
            if resp:
                status = "ERROR" if resp.error else "OK"
                if resp.response:
                    status = resp.response.get("status", status).upper()
                duration_str = f"{resp.duration_ms:.0f}ms" if resp.duration_ms else "?"
                if resp.duration_ms:
                    total_duration += resp.duration_ms

                lines.append(f"         Response: {status} | Latency: {duration_str}")

                # Task lifecycle (A2A mode)
                if resp.metadata and resp.metadata.get("task_id"):
                    task_id = resp.metadata["task_id"]
                    task_state = resp.metadata.get("task_state", "?")
                    lines.append(f"         Task: {task_id[:12]}... [{task_state}]")

                # Artifact summary
                if resp.response:
                    artifact_summary = resp.response.get("artifact_summary")
                    if artifact_summary and artifact_summary != "none":
                        lines.append(f"         Artifact: {artifact_summary}")
                    elif resp.response.get("message"):
                        lines.append(f"         Message: {resp.response['message'][:100]}")
                    if resp.response.get("has_result"):
                        lines.append(f"         Has Result: Yes")

                # Metadata
                if resp.metadata:
                    meta_parts = []
                    for key in (
                        "agent_type", "images_analyzed", "image_count",
                        "images_downloaded", "thresholds_used", "gemini_model",
                        "agents_consulted", "error_type", "artifacts_count",
                    ):
                        if key in resp.metadata:
                            val = resp.metadata[key]
                            if key == "thresholds_used":
                                meta_parts.append(f"thresholds={len(val)} categories")
                            elif isinstance(val, list):
                                meta_parts.append(f"{key}=[{', '.join(str(v) for v in val)}]")
                            else:
                                meta_parts.append(f"{key}={val}")
                    if meta_parts:
                        lines.append(f"         Metadata: {', '.join(meta_parts)}")

                if resp.error:
                    lines.append(f"         ERROR: {resp.error}")
            else:
                lines.append(f"         Response: (no response recorded)")

            lines.append("")
            step += 1

        lines.append("-" * 70)
        if total_duration > 0:
            lines.append(f"Total agent latency: {total_duration:.0f}ms")
        lines.append(f"Total A2A calls: {request_count} requests, {discovery_count} discoveries")
        return "\n".join(lines)

    def get_communication_stats(self) -> Dict[str, Any]:
        """Get statistics about A2A communications."""
        if not self.communications:
            return {"total": 0}
        
        protocols = {}
        agent_pairs = {}
        errors = 0
        
        for comm in self.communications:
            protocols[comm.protocol] = protocols.get(comm.protocol, 0) + 1
            pair = f"{comm.source_agent}->{comm.target_agent}"
            agent_pairs[pair] = agent_pairs.get(pair, 0) + 1
            if comm.error:
                errors += 1
        
        durations = [c.duration_ms for c in self.communications if c.duration_ms]
        
        return {
            "total": len(self.communications),
            "protocols": protocols,
            "agent_pairs": agent_pairs,
            "errors": errors,
            "error_rate": errors / len(self.communications) if self.communications else 0,
            "avg_duration_ms": sum(durations) / len(durations) if durations else 0,
            "min_duration_ms": min(durations) if durations else 0,
            "max_duration_ms": max(durations) if durations else 0
        }


# Global logger instance
_a2a_logger: Optional[A2ALogger] = None


def get_a2a_logger() -> A2ALogger:
    """Get or create global A2A logger instance."""
    global _a2a_logger
    if _a2a_logger is None:
        _a2a_logger = A2ALogger()
    return _a2a_logger


def set_a2a_logger(logger: A2ALogger):
    """Set global A2A logger instance."""
    global _a2a_logger
    _a2a_logger = logger
