from fastapi import FastAPI, File, UploadFile, Request, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
from pydantic import BaseModel
from contextlib import asynccontextmanager

global_vars = {}

@asynccontextmanager
async def lifespan(app:FastAPI):
    config = PeftConfig.from_pretrained("finetuned-hindi-model-8k")
    base = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path)
    model = PeftModel.from_pretrained(base, "finetuned-hindi-model-8k")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path)
    global_vars ["config"] = config
    global_vars ["model"] = model
    global_vars ["base"] = base
    global_vars ["tokenizer"] = tokenizer
    
    yield

app = FastAPI(lifespan=lifespan)
origins = [
    "http://localhost.tiangolo.com",
    "https://localhost.tiangolo.com",
    "http://localhost",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InputRequest(BaseModel):
    input: str





@app.post("/check")
async def check_error(input_body: InputRequest):   
    model = global_vars['model']
    tokenizer = global_vars['tokenizer']
    
    tokenizer.pad_token = tokenizer.eos_token

    merged_model = model.merge_and_unload()
    messages = [
    {"role": "system", "content": "You are a hindi language expert in error correction. Correct any type of hindi error you see in the given line and return the corrected version as output."},
    {"role": "user", "content": f"Correct grammar for: {input_body.input}"},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True # Important for starting new conversations
    ).to(model.device)

    generated_ids = merged_model.generate(
    input_ids=input_ids,
    max_new_tokens=512, # Adjust as needed
    do_sample=False,
    num_beams=1,
    repetition_penalty=1.1,
    )
    output_text = tokenizer.decode(generated_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
    return {
        "output":output_text
    }