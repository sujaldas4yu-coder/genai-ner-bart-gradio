## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:
Large amounts of text, such as news articles, emails and reports, contain important names of people, organisations and places. Finding them by hand is slow. An automatic way to extract these names would speed up search, sorting and analysis. This experiment builds a Named Entity Recognition (NER) application using a pre-trained BERT model (dslim/bert-base-NER) and a Gradio web interface. The application identifies people, organisations, locations and miscellaneous entities in text typed by the user and highlights them.

### DESIGN STEPS:

#### STEP 1:
Load the pre-trained NER model

Use the BERT model dslim/bert-base-NER, through the Hugging Face API with an access token.
If the API isn’t available, run the same model locally with the transformers library.

#### STEP 2:
Process the model’s output

The model returns word pieces tagged with labels such as B-PER, I-PER, B-LOC and B-ORG.
A merge function joins the continuation pieces (the I- tags and ## fragments) into whole entities. It also updates their positions and averages their confidence scores.

#### STEP 3:
Build the interface and test

Create a Gradio web app with a text box for input and a highlighted-text output.
Enter test sentences with people, places and organisations, and check that each entity is found and labelled correctly.

### PROGRAM:
```python
import sys, os, json, subprocess, importlib

# Install required packages
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "gradio", "requests", "python-dotenv", "transformers", "torch"
])

importlib.invalidate_caches()

import requests
import gradio as gr
from dotenv import load_dotenv, find_dotenv

# Load environment variables
_ = load_dotenv(find_dotenv())

hf_api_key = os.environ.get("HF_API_KEY")

API_URL = os.environ.get(
    "HF_API_NER_BASE",
    "https://api-inference.huggingface.co/models/dslim/bert-base-NER"
)

_local_pipe = None


# Load local model
def get_local_pipe():
    global _local_pipe

    if _local_pipe is None:
        from transformers import pipeline

        _local_pipe = pipeline(
            "token-classification",
            model="dslim/bert-base-NER"
        )

    return _local_pipe


# Get predictions from Hugging Face API or local model
def get_completion(inputs, parameters=None, ENDPOINT_URL=API_URL):

    if hf_api_key:
        headers = {
            "Authorization": f"Bearer {hf_api_key}",
            "Content-Type": "application/json"
        }

        data = {"inputs": inputs}

        if parameters is not None:
            data["parameters"] = parameters

        try:
            response = requests.post(
                ENDPOINT_URL,
                headers=headers,
                data=json.dumps(data),
                timeout=30
            )

            result = response.json()

            if isinstance(result, list):
                return result

            print("API did not return entities, using local model.")
            print("Reply:", result)

        except Exception as e:
            print("API failed, using local model.")
            print("Reason:", e)

    # Fallback to local model
    output = get_local_pipe()(inputs)

    for t in output:
        t["score"] = float(t["score"])

    return output


# Merge split tokens into complete entities
def merge_tokens(tokens):

    merged_tokens = []

    for token in tokens:

        if not all(k in token for k in ("start", "end", "entity", "word")):
            continue

        entity_type = token["entity"].replace("B-", "").replace("I-", "")

        if merged_tokens:

            last = merged_tokens[-1]

            last_entity_type = last["entity"].replace("B-", "").replace("I-", "")

            # Merge tokens belonging to the same entity
            if entity_type == last_entity_type and token["start"] <= last["end"] + 1:

                word = token["word"]

                # Remove ## from subword tokens
                if word.startswith("##"):
                    last["word"] += word[2:]
                else:
                    last["word"] += " " + word

                last["end"] = token["end"]

                last["score"] = (
                    last["score"] + token["score"]
                ) / 2

                continue

        # Start a new entity
        merged_tokens.append({
            "start": token["start"],
            "end": token["end"],
            "entity": token["entity"],
            "word": token["word"],
            "score": token["score"]
        })

    return merged_tokens


# Named Entity Recognition function
def ner(input_text):

    output = get_completion(input_text)

    if not output or not isinstance(output, list):
        return {
            "text": input_text,
            "entities": []
        }

    return {
        "text": input_text,
        "entities": merge_tokens(output)
    }


# Test the model
test = ner("My name is Sujal and I live in Chennai")

print("\nDetected Entities:")

for e in test["entities"]:
    print(
        e["word"],
        "->",
        e["entity"],
        round(e["score"], 3)
    )


# Close previous Gradio instances
gr.close_all()


# Create Gradio interface
demo = gr.Interface(
    fn=ner,

    inputs=gr.Textbox(
        label="Text to analyze",
        lines=4,
        placeholder="Type or paste a sentence here..."
    ),

    outputs=gr.HighlightedText(
        label="Named Entities"
    ),

    title="Named Entity Recognition (NER)",

    description=(
        "Finds people (PER), organizations (ORG), "
        "locations (LOC) and misc (MISC) in text."
    ),

    examples=[
        "My name is Sujal and I live in Chennai",
        "Google was founded by Larry Page and Sergey Brin in California",
        "Sundar Pichai is the CEO of Google and works in Mountain View",
        "Elon Musk founded SpaceX and Tesla",
        "Microsoft is headquartered in Redmond, Washington"
    ]
)


# Launch the application
demo.launch()
```

### OUTPUT:
<img width="1896" height="1038" alt="image" src="https://github.com/user-attachments/assets/c2a4372e-3ca7-4056-8492-0dc79da7f5b0" />

### RESULT:
A Named Entity Recognition application was designed and implemented using the pre-trained BERT model dslim/bert-base-NER and a Gradio interface. For input sentences, the application correctly identified people (PER), organisations (ORG) and locations (LOC), and displayed them highlighted with their labels. The merge function combined split word pieces into complete names. Thus, the NER application was successfully developed and tested.
