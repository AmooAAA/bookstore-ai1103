import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import uuid
import aiofiles
from io import BytesIO

# 匯入 (這部分都正確)
from training.model_multiview import MultiViewResNet
from predict_fuse import predict_single_book
from utils.utils import describe_condition

app = FastAPI()

# CORS (已修正)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"], 
    allow_headers=["*"],
)

# 靜態檔案 (已成功)
UPLOAD_DIR = "static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# 載入模型 (不變)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MultiViewResNet().to(device)
model.load_state_dict(torch.load("multiview_book_model.pt", map_location=device))
model.eval()


@app.get("/")
async def index():
    return FileResponse("index.html", media_type="text/html")


@app.post("/predict")
async def predict(
        front: UploadFile | None = File(None),
        spine: UploadFile | None = File(None),
        back: UploadFile | None = File(None)
):
    files = {"front": front, "spine": spine, "back": back}
    if not any(files.values()):
        return {"error": "請至少上傳一張圖片"}

    # 1. 讀取 & 2. 建立 PIL 圖片 (已成功)
    img_front_bytes = await front.read() if front else None
    img_spine_bytes = await spine.read() if spine else None
    img_back_bytes = await back.read() if back else None
    img_front = Image.open(BytesIO(img_front_bytes)).convert("RGB") if img_front_bytes else None
    img_spine = Image.open(BytesIO(img_spine_bytes)).convert("RGB") if img_spine_bytes else None
    img_back = Image.open(BytesIO(img_back_bytes)).convert("RGB") if img_back_bytes else None

    # 3. 儲存圖片
    image_url = None
    if front and img_front_bytes:
        try:
            file_extension = os.path.splitext(front.filename)[-1]
            
            # 🔽🔽🔽 [ 🟢 修正點：修正 'file_filename' 打字錯誤 ] 🔽🔽🔽
            unique_filename = f"{uuid.uuid4()}{file_extension}" 
            # 🔼🔼🔼 [ 🟢 修正點 ] 🔼🔼🔼

            saved_front_path = os.path.join(UPLOAD_DIR, unique_filename)
            async with aiofiles.open(saved_front_path, 'wb') as out_file:
                await out_file.write(img_front_bytes)
            image_url = f"http://127.0.0.1:8000/static/uploads/{unique_filename}"
            print(f"✅ 圖片已儲存至: {image_url}")
        except Exception as e:
            print(f"❌ 儲存圖片失敗: {e}")
            pass

    # 4. 取得 attrs (巢狀字典)
    attrs_nested_dict = predict_single_book(
        model, device,
        front_img=img_front,
        spine_img=img_spine,
        back_img=img_back
    )
    
    if isinstance(attrs_nested_dict, dict) and attrs_nested_dict.get("error"):
        return attrs_nested_dict

    # 5. 解開字典 (已修正)
    attrs = None
    try:
        first_value = list(attrs_nested_dict.values())[0]
        if isinstance(first_value, dict):
            attrs = first_value
        else:
            # [ 🟢 修正點 2：如果回傳的不是字典 (例如 'A 級')，就直接用它 ]
            # 我們將用這個字串當作 'desc' 和 'level'
            attrs = {"string_value": str(first_value)}
            
    except Exception as e:
         print(f"❌ 解析 AI 字典時失敗: {e}")
         attrs = {"error": f"AI 字典解析失敗: {e}"}

    # 6. 描述書況
    try:
        # 檢查 'attrs' 是否是我們預期的字典
        if "corner" in attrs:
            level, desc, score = describe_condition(attrs)
        else:
            # 如果 'attrs' 只有 'string_value' 或 'error'
            final_string = attrs.get("string_value", "AI 分析失敗")
            level = final_string
            desc = final_string
            score = 0.0

    except Exception as e:
        print(f"❌ 描述書況時發生錯誤: {e}")
        level = "描述失敗"
        desc = str(e)
        score = 0.0


    # 7. 準備回傳 (不變)
    response_data = {
        "level": level,
        "score": round(float(score), 2),
        "desc": desc,
        "condition": desc # 多加一個 condition 欄位
    }
    if image_url:
        response_data["image_url"] = image_url
    else:
        response_data["image_url"] = None 

    return response_data