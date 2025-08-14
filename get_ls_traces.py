from langsmith import Client
from datetime import datetime, timedelta, timezone
import json
import re
import os
import logging
from typing import List, Dict, Any, Optional
from uuid import UUID

# Configure logging
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
PROJECT_NAME = os.getenv('LANGSMITH_PROJECT_NAME', '')
DEFAULT_TIME_WINDOW_HOURS = int(os.getenv('DEFAULT_HOURS_BACK', '1'))  # How many hours back to look for traces
DEFAULT_END_TIME_OFFSET_DAYS = int(os.getenv('DEFAULT_END_TIME_OFFSET_DAYS', '0'))  # How many days before now to end the window (0 = up to now)
DEFAULT_DATA_COUNT = int(os.getenv('DEFAULT_TRACE_COUNT', '2'))  # 0 = all, or set a positive integer for a limit

# Custom JSON encoder to handle UUID objects
class UUIDEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, UUID):
            return str(obj)
        return super().default(obj)

def get_langsmith_client() -> Optional[Client]:
    """Get LangSmith client with API key from environment."""
    api_key = os.getenv('LANGSMITH_API_KEY')
    if not api_key:
        return None
    
    # Disable OpenTelemetry to avoid UUID conversion errors
    os.environ.setdefault('LANGSMITH_TRACING_ENABLED', 'false')
    
    try:
        return Client(api_key=api_key)
    except Exception as e:
        logger.warning(f"Error creating LangSmith client: {e}")
        return None

def remove_last_timestamp_and_after(text: str) -> str:
    """
    Remove the last ISO timestamp (format: [YYYY-MM-DDTHH:MM:SS.mmmZ]) and everything after it.
    """
    timestamps = list(re.finditer(r'\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z\]', text))
    if timestamps:
        last_timestamp = timestamps[-1]
        return text[:last_timestamp.start()].strip()
    return text

def process_assistant_message(message_text: str) -> tuple[str, str]:
    """
    Parse the assistant's message JSON and extract the 'response' field and 'interaction_state'.
    Returns (response_text, interaction_state).
    """
    try:
        message = json.loads(message_text)
        response = message.get('response', message_text)
        interaction_state = message.get('interaction_state', 'UNKNOWN')
        return response, interaction_state
    except (json.JSONDecodeError, KeyError):
        return message_text, 'UNKNOWN'

def process_inputs(run) -> Dict[str, Any]:
    """
    Convert a LangSmith run into a normalized dict with messages and metadata.
    """
    current_run = {}
    messages = []
    trace_id = str(run.trace_id)
    
    try:
        interaction_state = 'UNKNOWN'  # Default interaction state
        
        for turn in run.inputs['input']:
            message = {}
            if 'role' in turn:
                message['role'] = turn['role']
                if turn['role'] == 'assistant':
                    content, state = process_assistant_message(turn['content'][-1]['text'])
                    message['content'] = content
                    # Update interaction state if found
                    if state != 'UNKNOWN':
                        interaction_state = state
                elif turn['role'] == 'system':
                    content = turn['content']
                    if "Previous conversation context" in content:
                        message['content'] = remove_last_timestamp_and_after(content)
                    else:
                        message['content'] = content
                else:
                    message['content'] = turn['content']
            elif 'type' in turn:
                if turn['type'] == 'function_call':
                    message['role'] = 'tool_call'
                    message['content'] = f"Assistant determined to invoke function {turn['name']}"
                elif turn['type'] == 'function_call_output':
                    message['role'] = 'tool'
                    tool_output = json.loads(turn['output'])
                    message['content'] = tool_output['text']
            else:
                raise ValueError(f"Unable to parse message turn {turn}")
            messages.append(message)

        # Process output message
        outputs = run.outputs
        last_output = outputs['output'][-1]
        output_message = {}
        if last_output['type'] == 'function_call':
            output_message['role'] = 'tool_call'
            output_message['content'] = f"Assistant determined to invoke function {last_output['name']}"
        elif last_output['type'] == 'message':
            output_message['role'] = last_output['role']
            content, state = process_assistant_message(last_output['content'][-1]['text'])
            output_message['content'] = content
            # Update interaction state if found in output
            if state != 'UNKNOWN':
                interaction_state = state
        else:
            raise ValueError(f"Unexpected output type {last_output['type']}")
        messages.append(output_message)

        current_run['timestamp'] = run.start_time
        current_run['messages'] = messages
        current_run['trace_id'] = trace_id
        current_run['run_id'] = run.id
        current_run['run_name'] = run.name
        current_run['status'] = run.status
        current_run['interaction_state'] = interaction_state
    except Exception as ex:
        logger.error(f"Error processing run {run.id}: {ex}")
        return {}
    
    return current_run

def get_traces(
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    count: int = DEFAULT_DATA_COUNT,
    project_name: str = PROJECT_NAME,
    target_trace_id: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Retrieve and process LangSmith traces for the specified project and time window.
    
    Args:
        start_date: Start time for trace retrieval (defaults to now - 1 hour)
        end_date: End time for trace retrieval (defaults to now)
        count: Maximum number of traces to retrieve (0 = all)
        project_name: LangSmith project name
        target_trace_id: Optional specific trace ID to find. If provided, 
                         stops processing once the target trace is found.
    
    Returns:
        List of trace dictionaries with processed messages and metadata
    """
    client = get_langsmith_client()
    if not client:
        logger.error("LANGSMITH_API_KEY not found in environment variables")
        return []
    
    # Validate inputs
    if count < 0:
        logger.error("count must be non-negative")
        return []
    
    if start_date and end_date and start_date >= end_date:
        logger.error("start_date must be before end_date")
        return []
    
    # Set default time window if not provided
    if end_date is None:
        end_date = datetime.now(timezone.utc) - timedelta(days=DEFAULT_END_TIME_OFFSET_DAYS)
    if start_date is None:
        start_date = end_date - timedelta(hours=DEFAULT_TIME_WINDOW_HOURS)
    
    logger.info(f"Querying from {start_date} to {end_date} for project {project_name}")
    if target_trace_id:
        logger.info(f"Looking for specific trace ID: {target_trace_id}")
    
    try:
        limit = None
        runs = client.list_runs(
            project_name=project_name,
            start_time=start_date,
            end_time=end_date,
            filter='and(eq(name, "Response"), notlike(inputs, "%classification agent%"))',
            limit=limit
        )
        
        all_messages = []
        seen_trace_ID = set()  # Track seen trace ID to prevent duplicates
        processed_trace_ID = set()  # Track successfully processed trace ID
        found_target_trace = False  # Track if we found the target trace
        i = -1  # Initialize i to -1 so i+1 = 0 if no runs
        
        for i, run in enumerate(runs):
            if count > 0 and i >= count:
                break
            
            # Check if this is a target trace we're looking for
            is_target_trace = target_trace_id and str(run.trace_id) == target_trace_id
            
            # If we're looking for specific trace IDs, skip non-target traces
            if target_trace_id and not is_target_trace:
                continue
            
            # Skip if we've already successfully processed this trace_id
            if run.trace_id in processed_trace_ID:
                continue
            
            # Skip if we've already seen this trace_id and it failed to process
            if run.trace_id in seen_trace_ID:
                continue
            
            seen_trace_ID.add(run.trace_id)
            
            # If this is a target trace, mark it as found and process it
            if is_target_trace:
                found_target_trace = True
                logger.info(f"Found target trace {run.trace_id}")
                # Don't break here - we need to process it first
            
            # Validate run data before processing
            if not hasattr(run, 'inputs') or not run.inputs:
                logger.warning(f"Run {run.id} has no inputs, skipping")
                continue
                
            if not hasattr(run, 'outputs') or not run.outputs:
                logger.warning(f"Run {run.id} has no outputs, skipping")
                continue
            
            current_run = process_inputs(run)
            if current_run:  # Only add if processing was successful
                all_messages.append(current_run)
                processed_trace_ID.add(run.trace_id)
            else:
                logger.warning(f"Failed to process trace {run.trace_id}")
            
            # Double-check if we've found the target trace (in case we missed it earlier)
            if target_trace_id and found_target_trace:
                logger.info(f"Found target trace! Stopping early.")
                break
        
        logger.info(f"Successfully processed {len(all_messages)} unique traces out of {i+1} total runs")
        if target_trace_id:
            if found_target_trace:
                logger.info(f"Found target trace: {target_trace_id}")
            else:
                logger.warning(f"Target trace not found: {target_trace_id}")
        return all_messages
        
    except Exception as e:
        logger.error(f"Error retrieving LangSmith traces: {e}")
        return []
