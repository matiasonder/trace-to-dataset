#!/usr/bin/env python3
"""
Simple script to retrieve LangSmith traces and convert to JSON.
This is an MVP version that gets traces from the last hour by default.
"""

import json
import sys
import os
import argparse
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from get_ls_traces import get_traces
from trace_converter import convert_traces_to_dataset, save_dataset


def main():
    """Main function to retrieve traces and output as JSON."""
    
    # Load environment variables from .env file
    load_dotenv()
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Retrieve LangSmith traces and convert to dataset format')
    parser.add_argument('--trace-id', type=str, help='Specific trace ID to search for')
    parser.add_argument('--trace-ids', type=str, help='Comma-separated list of trace IDs to search for')
    parser.add_argument('--hours-back', type=int, default=720, help='Hours back to search (default: 720 = 30 days)')
    parser.add_argument('--count', type=int, default=10, help='Maximum number of traces to retrieve (default: 10)')
    parser.add_argument('--output', type=str, default='dataset.json', help='Output filename for dataset (saved in datasets/ folder, default: dataset.json)')
    parser.add_argument('--dataset-name', type=str, default='LangSmith Traces Dataset', help='Name of the dataset')
    parser.add_argument('--dataset-description', type=str, default='Dataset created from LangSmith traces', help='Description of the dataset')
    
    args = parser.parse_args()
    
    # Set time window
    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(hours=args.hours_back)
    
    print(f"Retrieving traces from {start_date} to {end_date}")
    
    if args.trace_id:
        # Single trace ID mode
        trace_ids = [args.trace_id.strip()]
        print(f"Looking for specific trace ID: {args.trace_id}")
    elif args.trace_ids:
        # Multiple trace IDs mode
        trace_ids = [tid.strip() for tid in args.trace_ids.split(',')]
        print(f"Looking for {len(trace_ids)} trace IDs: {', '.join(trace_ids)}")
    else:
        # Default mode - get recent traces
        trace_ids = None
        print("No specific trace IDs provided, getting recent traces")
    
    if trace_ids:
        # Search for specific trace IDs
        traces = []
        found_trace_ids = []
        
        for trace_id in trace_ids:
            print(f"🔍 Searching for trace ID: {trace_id}")
            # Use target_trace_id to stop processing once found
            trace_results = get_traces(
                start_date=start_date,
                end_date=end_date,
                count=0,  # Get all traces when looking for specific IDs
                project_name=os.getenv('LANGSMITH_PROJECT_NAME', ''),
                target_trace_id=trace_id
            )
            
            # Filter to only the requested trace ID
            matching_traces = [trace for trace in trace_results if trace.get('trace_id') == trace_id]
            if matching_traces:
                traces.extend(matching_traces)
                found_trace_ids.append(trace_id)
                print(f"✅ Found trace: {trace_id}")
            else:
                print(f"❌ Trace ID {trace_id} not found in the specified time window!")
        
        if not traces:
            print(f"❌ None of the requested trace IDs were found!")
            sys.exit(1)
        else:
            print(f"✅ Found {len(found_trace_ids)} out of {len(trace_ids)} requested traces")
    else:
        # Get traces using the default settings
        traces = get_traces(
            start_date=start_date,
            end_date=end_date,
            count=args.count,
            project_name=os.getenv('LANGSMITH_PROJECT_NAME', '')
        )
        
        if not traces:
            print("❌ No traces found!")
            sys.exit(1)
    
    print(f"✅ Retrieved {len(traces)} traces")
    
    # Convert traces to dataset format
    print("🔄 Converting traces to dataset format...")
    dataset = convert_traces_to_dataset(
        traces=traces,
        dataset_name=args.dataset_name,
        dataset_description=args.dataset_description
    )
    
    # Save dataset to file
    save_dataset(dataset, args.output)
    
    # Also print a summary
    print(f"\n📋 Dataset Summary:")
    print(f"   Name: {dataset['name']}")
    print(f"   Description: {dataset['description']}")
    print(f"   Version: {dataset['version']}")
    print(f"   Cases: {len(dataset['cases'])}")
    print(f"   Created: {dataset['metadata']['created_at']}")

if __name__ == "__main__":
    main()
