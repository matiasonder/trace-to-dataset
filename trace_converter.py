"""
Conversion module to transform LangSmith traces into dataset format.
"""

import json
from datetime import datetime
from typing import List, Dict, Any, Optional
from uuid import uuid4


def convert_traces_to_dataset(
    traces: List[Dict[str, Any]], 
    dataset_name: str = "LangSmith Traces Dataset",
    dataset_description: str = "Dataset created from LangSmith traces",
    version: str = "1.0.0"
) -> Dict[str, Any]:
    """
    Convert a list of LangSmith traces to the dataset format.
    
    Args:
        traces: List of trace dictionaries from get_traces
        dataset_name: Name of the dataset
        dataset_description: Description of the dataset
        version: Version of the dataset
    
    Returns:
        Dictionary in the dataset format
    """
    
    cases = []
    
    for i, trace in enumerate(traces):
        case = convert_trace_to_case(trace, i)
        if case:
            cases.append(case)
    
    dataset = {
        "name": dataset_name,
        "description": dataset_description,
        "version": version,
        "cases": cases,
        "metadata": {
            "created_at": datetime.now().isoformat().split('T')[0],
            "created_by": "trace_to_dataset_converter",
            "source": "langsmith_traces",
            "total_traces": len(traces),
            "converted_cases": len(cases),
            "focus_areas": [
                "conversation_flow",
                "message_processing",
                "interaction_tracking"
            ]
        }
    }
    
    return dataset


def convert_trace_to_case(trace: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """
    Convert a single trace to a dataset case.
    
    Args:
        trace: Single trace dictionary
        index: Index for generating unique case ID
    
    Returns:
        Dictionary representing a case, or None if conversion fails
    """
    try:
        # Extract messages from the trace
        messages = trace.get('messages', [])
        if not messages:
            return None
        
        # Convert messages to the required format (only user messages)
        formatted_messages = []
        for msg in messages:
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            
            # Skip empty messages
            if not content or not content.strip():
                continue
            
            # Only include user messages
            if role != 'user':
                continue
            
            # Remove dashes from content
            cleaned_content = content.strip().replace('-', '')
                
            formatted_messages.append({
                "role": role,
                "content": cleaned_content
            })
        
        if not formatted_messages:
            return None
        
        # Generate case ID
        trace_id = trace.get('trace_id', str(uuid4()))
        case_id = f"trace_{trace_id[:8]}_{index}"
        
        # Extract reference outputs
        reference_outputs = {
            "response": extract_response(trace),
            "summary": generate_summary(trace),
            "interaction_state": trace.get('interaction_state', 'UNKNOWN')
        }
        
        case = {
            "id": case_id,
            "messages": formatted_messages,
            "description": f"Trace conversation from {trace.get('timestamp', 'unknown time')}",
            "reference_outputs": reference_outputs
        }
        
        return case
        
    except Exception as e:
        print(f"Error converting trace {trace.get('trace_id', 'unknown')}: {e}")
        return None


def extract_response(trace: Dict[str, Any]) -> str:
    """
    Extract the main response from a trace.
    
    Args:
        trace: Trace dictionary
    
    Returns:
        Response string
    """
    messages = trace.get('messages', [])
    
    # Look for the last assistant message
    for msg in reversed(messages):
        if msg.get('role') == 'assistant':
            content = msg.get('content', '')
            if content:
                return content
    
    # Fallback to any message content
    for msg in messages:
        content = msg.get('content', '')
        if content:
            return content
    
    return "No response available"


def generate_summary(trace: Dict[str, Any]) -> str:
    """
    Generate a summary of the trace interaction.
    
    Args:
        trace: Trace dictionary
    
    Returns:
        Summary string
    """
    messages = trace.get('messages', [])
    user_messages = [msg.get('content', '') for msg in messages if msg.get('role') == 'user']
    assistant_messages = [msg.get('content', '') for msg in messages if msg.get('role') == 'assistant']
    
    summary_parts = []
    
    if user_messages:
        summary_parts.append(f"User made {len(user_messages)} request(s)")
    
    if assistant_messages:
        summary_parts.append(f"Assistant provided {len(assistant_messages)} response(s)")
    
    interaction_state = trace.get('interaction_state', 'UNKNOWN')
    summary_parts.append(f"Interaction state: {interaction_state}")
    
    return ". ".join(summary_parts) if summary_parts else "Conversation summary unavailable"


def save_dataset(dataset: Dict[str, Any], filename: str = "dataset.json") -> None:
    """
    Save the dataset to a JSON file in a datasets folder.
    
    Args:
        dataset: Dataset dictionary
        filename: Output filename
    """
    import os
    
    # Create datasets folder if it doesn't exist
    datasets_dir = "datasets"
    os.makedirs(datasets_dir, exist_ok=True)
    
    # Create full path for the file
    filepath = os.path.join(datasets_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"✅ Dataset saved to {filepath}")
    print(f"📊 Total cases: {len(dataset['cases'])}")
    print(f"📈 Dataset version: {dataset['version']}")
