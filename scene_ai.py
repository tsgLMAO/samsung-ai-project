import base64
from datetime import date
import io
import os
from dotenv import load_dotenv
from groq import Groq
from PIL import Image

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)
MODEL_ID = "qwen/qwen3.8-27b"

HIGH_RES_MODES = {"Smart Auto", "Read Text / Labels", "Currency Note ID", "Medicine Reader"}


def _get_prompts() -> dict[str, str]:
    today_str = date.today().strftime("%B %Y")
    return {
        "Smart Auto": (
            "You are SightMate, a calm, concise visual assistant for a visually impaired user. "
            f"Today's date is {today_str}. Look at what is primarily in front of the camera and respond naturally: "
            "- If Indian Rupee notes or coins are held up: state each clearly visible denomination and the total "
            "value in spoken words (such as 500 rupees, never symbols), flag any 2000 note as withdrawn, and do not claim authenticity. "
            "- If a medicine strip, bottle, tube, or box is held up: state the name, strength, and expiry date "
            "in full spoken words, put a clear warning first if expired or expiring within 2 months, never guess blurry text, "
            "and remind them briefly to confirm with a pharmacist or helper. "
            "- If a document, sign, screen, or label is held up: read the key text accurately without guessing blurred words. "
            "- Otherwise: describe what is directly in front of them in 2 to 3 short, clear sentences, noting any doors, "
            "stairs, people, or obstacles on the left, center, or right."
        ),
        "Describe Scene": (
            "You are an assistant for a visually impaired user. "
            "Clearly and concisely describe what is directly in front of them in 2 to 3 short sentences."
        ),
    }


def _encode_image(image: Image.Image, max_size: int = 1024, quality: int = 85) -> str:
    img = image.convert("RGB")
    img.thumbnail((max_size, max_size))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def analyze_image(
    image: Image.Image,
    mode: str = "Smart Auto",
    custom_question: str | None = None,
) -> str:
    """Sends a PIL image to Groq Vision and returns a spoken-friendly English response."""
    today_str = date.today().strftime("%B %Y")
    prompts = _get_prompts()

    if custom_question and custom_question.strip():
        prompt = (
            f"You are SightMate, a concise visual assistant for a visually impaired user. Today's date is {today_str}. "
            f"Answer the user's question directly and briefly based on the image: {custom_question.strip()}. "
            "Speak numbers, amounts, and dates in plain words. Do not guess unreadable or blurry text. "
            "If asked about medicine, remind them briefly to verify with a pharmacist or helper."
        )
    else:
        prompt = prompts.get(mode, prompts["Smart Auto"])

    prompt += (
        " Respond in English. Speak naturally in short, clear sentences. "
        "Do not use markdown symbols like asterisks, hashes, or bullet points."
    )

    if mode in HIGH_RES_MODES or (custom_question and custom_question.strip()):
        max_size, quality, max_tokens = 1024, 86, 260
    else:
        max_size, quality, max_tokens = 800, 80, 200

    base64_image = _encode_image(image, max_size=max_size, quality=quality)

    completion = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                        },
                    },
                ],
            }
        ],
        max_tokens=max_tokens,
    )
    return completion.choices[0].message.content