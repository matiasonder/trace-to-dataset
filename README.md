# Trace to Dataset Converter

A simple MVP tool to convert LangSmith traces into evaluation dataset format.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Create a `.env` file** with your LangSmith credentials:
   ```
   LANGSMITH_API_KEY=your_api_key_here
   LANGSMITH_PROJECT_NAME=your_project_name_here
   ```

## Usage

### Basic Usage

```bash
# Get recent traces (last 30 days, up to 10 traces)
python main.py

# Get a specific trace by ID
python main.py --trace-id "30806669-0fc3-4452-b039-47bca908d747"

# Get multiple specific traces
python main.py --trace-ids "trace1,trace2,trace3"
```

### Advanced Options

```bash
# Custom time window (last 48 hours)
python main.py --hours-back 48

# Get more traces (up to 50)
python main.py --count 50

# Custom output filename
python main.py --output "my_dataset.json"

# Custom dataset name and description
python main.py --dataset-name "My Custom Dataset" --dataset-description "Dataset for testing"
```

## Output

- Datasets are saved in the `datasets/` folder
- Default filename: `dataset.json`
- Format follows the evaluation dataset structure with cases, messages, and reference outputs

## Files

- `main.py` - Main script
- `get_ls_traces.py` - LangSmith trace retrieval
- `trace_converter.py` - Conversion to dataset format
- `requirements.txt` - Dependencies
- `datasets/` - Output folder for generated datasets

## Example Output Structure

```json
{
  "name": "LangSmith Traces Dataset",
  "description": "Dataset created from LangSmith traces",
  "version": "1.0.0",
  "cases": [
    {
      "id": "trace_30806669_0",
      "messages": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"}
      ],
      "description": "Trace conversation from 2024-01-15",
      "reference_outputs": {
        "response": "Hi there!",
        "summary": "User made 1 request(s). Assistant provided 1 response(s). Interaction state: FULFILLED",
        "interaction_state": "FULFILLED"
      }
    }
  ],
  "metadata": {
    "created_at": "2024-01-15",
    "created_by": "trace_to_dataset_converter",
    "source": "langsmith_traces"
  }
}
```
