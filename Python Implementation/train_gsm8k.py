from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType

# -------------------------------
# Load Dataset
# -------------------------------
dataset = load_dataset("openai/gsm8k", "main")

train_data = dataset["train"].select(range(3000))
test_data = dataset["test"].select(range(1000))


# -------------------------------
# Tokenizer
# -------------------------------
model_name = "meta-llama/Llama-3.2-1B"  # simulated if not available

tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize(example):
    prompt = f"Q: {example['question']}\nA: {example['answer']}"
    return tokenizer(prompt, truncation=True, padding="max_length", max_length=512)


train_data = train_data.map(tokenize)
test_data = test_data.map(tokenize)


# -------------------------------
# Model + LoRA
# -------------------------------
model = AutoModelForCausalLM.from_pretrained(model_name)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1
)

model = get_peft_model(model, lora_config)


# -------------------------------
# Training Args
# -------------------------------
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    logging_steps=50,
    evaluation_strategy="epoch"
)


# -------------------------------
# Trainer
# -------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data
)


# -------------------------------
# Train
# -------------------------------
trainer.train()


# -------------------------------
# Evaluate
# -------------------------------
metrics = trainer.evaluate()
print(metrics)
