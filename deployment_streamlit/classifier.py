
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, XLMRobertaConfig
from huggingface_hub import hf_hub_download

# Hugging Face repository
REPO_ID = "hemg3mimi/afaan-oromoo-news-classifier"

# Device
DEVICE = torch.device("cpu")

# Categories
CLASS_NAMES = [
    "business",
    "health",
    "politics",
    "sports",
    "technology"
]


class HierarchicalAfriBERTa(nn.Module):

    def __init__(self, config, num_labels=5):
        super().__init__()

        self.encoder = AutoModel.from_config(config)

        hidden_size = config.hidden_size

        self.token_attention = nn.Linear(hidden_size, 1)
        self.chunk_attention = nn.Linear(hidden_size, 1)

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_labels)
        )

    def encode_chunks(self, chunks, tokenizer, micro_batch_size=2):

        chunk_vectors = []

        for start in range(0, len(chunks), micro_batch_size):

            batch_chunks = chunks[start:start + micro_batch_size]

            input_ids = nn.utils.rnn.pad_sequence(
                [
                    torch.tensor(c, dtype=torch.long)
                    for c in batch_chunks
                ],
                batch_first=True,
                padding_value=tokenizer.pad_token_id
            ).to(DEVICE)

            attention_mask = (
                input_ids != tokenizer.pad_token_id
            ).long()

            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            hidden_states = outputs.last_hidden_state

            scores = self.token_attention(
                hidden_states
            ).squeeze(-1)

            scores = scores.masked_fill(
                attention_mask == 0,
                -1e9
            )

            weights = torch.softmax(scores, dim=1)

            chunk_representation = torch.sum(
                hidden_states * weights.unsqueeze(-1),
                dim=1
            )

            chunk_vectors.extend(chunk_representation)

        return torch.stack(chunk_vectors)

    def forward(self, articles, tokenizer, micro_batch_size=2):

        article_vectors = []

        for article in articles:

            chunk_vectors = self.encode_chunks(
                article["chunks"],
                tokenizer,
                micro_batch_size
            )

            scores = self.chunk_attention(
                chunk_vectors
            ).squeeze(-1)

            weights = torch.softmax(scores, dim=0)

            article_vector = torch.sum(
                chunk_vectors * weights.unsqueeze(-1),
                dim=0
            )

            article_vectors.append(article_vector)

        article_vectors = torch.stack(article_vectors)

        return self.classifier(article_vectors)


@torch.inference_mode()
def load_classifier():

    print("Loading AfriBERTa tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        REPO_ID,
        subfolder="tokenizer",
        token=True
    )

    print("Downloading trained model checkpoint...")

    checkpoint_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="final_best.pt",
        token=True
    )

    config = XLMRobertaConfig(
        vocab_size=70006,
        hidden_size=768,
        num_hidden_layers=10,
        num_attention_heads=6,
        intermediate_size=3072,
        max_position_embeddings=514,
        type_vocab_size=1,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    model = HierarchicalAfriBERTa(config, num_labels=5)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    print("AfriBERTa loaded successfully!")

    return model, tokenizer


def classify_article(article_text, model, tokenizer):

    if not article_text.strip():
        raise ValueError("Article cannot be empty.")

    token_ids = tokenizer.encode(
        article_text,
        add_special_tokens=False,
        truncation=False
    )

    chunks = [
        token_ids[i:i + 510]
        for i in range(0, len(token_ids), 510)
    ]

    chunks = [
        [tokenizer.bos_token_id] + chunk +
        [tokenizer.eos_token_id]
        for chunk in chunks
    ]

    article = {"chunks": chunks}

    with torch.inference_mode():

        logits = model(
            [article],
            tokenizer=tokenizer,
            micro_batch_size=2
        )

        probabilities = torch.softmax(
            logits, dim=-1
        )[0]

    predicted_id = probabilities.argmax().item()

    return {
        "category": CLASS_NAMES[predicted_id],
        "confidence": probabilities[predicted_id].item(),
        "probabilities": {
            CLASS_NAMES[i]: probabilities[i].item()
            for i in range(5)
        },
        "chunks": len(chunks)
    }
