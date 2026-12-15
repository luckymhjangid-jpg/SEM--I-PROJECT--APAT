import hashlib
import io 
from fastapi import FastAPI,HTTPException
from PIL import Image , UnidentifiedImageError

ALLOWED_MIME_TYPES = {"image/jpeg","image/png","image/webp"}
MAX_FILE_SIZE_BYTES = 10*1024*1024 

def process_ingested_image(image_bytes:bytes,content_type:str,filename:str) ->dict:


    if content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
        status_code =400,
        detail = "Unsupported file type, only PNG,JPEG,and WEBP images are allowed.",
    )

    size_bytes = len(image_bytes)
    if size_bytes == 0 :
        raise HTTPException(status_code=400, detail= "Upload image is empty.")

    if size_bytes > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=400,detail="Image exceeds the 10 MB maximum upload limit.",)




    try:
        with Image.open(io.BytesIO(image_bytes))  as img:
            img.verify()


        with Image.open(io.BytesIO(image_bytes)) as img:
            width,height = img.size
            img_format = img.format
            color_mode = img.mode
    except UnidentifiedImageError:
        raise HTTPException(
            status_code = 400,
            detail="Corrupted or invalid image file.",
        )
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to process the uploaded image.",
        )


    sha256_hash = hashlib.sha256(image_bytes).hexdigest()

    return {
        "filename": filename or "clipboard_paste.png",
        "format":img_format,
        "color_mode":color_mode,
        "dimensions":f"{width}x{height}",
        "size_kb":round(size_bytes/1024,2),
        "sha256_hash":sha256_hash,
    }
