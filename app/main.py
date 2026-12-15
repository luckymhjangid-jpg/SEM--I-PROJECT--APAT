from fastapi import FastAPI
from pydantic import BaseModel,EmailStr #sets the expected json paraments 

import bcrypt # For Password hashing 

import mysql.connector # to connect to my sql workbench 

from fastapi.middleware.cors import CORSMiddleware # 

import random # python package to generate random number 

#these libraries are specially for email

import os # gives the enviroment running variable 
import smtplib # speaks the protcol for connection
from email.message import EmailMessage # prepare the talking structure
from dotenv import load_dotenv # finds the key value pair in .env file and load them 
#enviroment variable

from fastapi import HTTPException #handles http exception sends status code to frontend
from datetime import datetime,timedelta,timezone
from fastapi    import Depends, HTTPException,File,UploadFile
from fastapi.security import HTTPBearer,HTTPAuthorizationCredentials
from ingestion_module import process_ingested_image

security = HTTPBearer() 


import jwt

load_dotenv() #actually loads the key value pair
JWT_SECRET_KEY =os.getenv("JWT_SECRET_KEY","dev-secret-key")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM","HS256")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_credentials =True,
    allow_methods =["*"],
    allow_headers = ["*"],
)
def get_db_connection():

    return mysql.connector.connect(
        host = "localhost", # tell python that mysql is on local host
        user = "root",
        password = "root",
        database ="APAT_DB"
    )

#we will send the reset code to the receiver (otp:str)
def send_otp_email(reciver_email:str , otp: str):
    sender_email = os.getenv("SENDER_EMAIL")
    app_password = os.getenv("SENDER_APP_PASSWORD")



#creating an msg object that contain the info that we will send further when creating 
#connection
    msg = EmailMessage()
    msg["Subject"] = "APAT Password Reset Code"
    msg["From"] = sender_email
    msg["To"] = reciver_email
    msg.set_content(f"Your APAT password reset OTP is:{otp}")






#creating connection to the google server
#to port 465
    with smtplib.SMTP_SSL("smtp.gmail.com" , 465) as server:
        server.login(sender_email , app_password) #login with my 
        #username and app_password
        server.send_message(msg)




#jwt
def create_access_token(user_id:int,username:str):


    # here using timezone.utc so that we can have standard time not indian time 
    # we are bascially create the same as  in the reset_expires 
    expire = datetime.now(timezone.utc) + timedelta(days=30)

    payload = {
        "sub" : str(user_id), # expects sub in string not ind (user_id is the primary int key)
        "username":username,


        "exp" : expire # we are passing the time expire in the token and the default name for 
        #token is "exp" , we are encoding this in payload later when the token came back 
        # fast checks and compare automatically that where the time is succeded according to
        # the "exp" in the token 

    }
    token = jwt.encode(payload,JWT_SECRET_KEY,algorithm=JWT_ALGORITHM) # jwt_ALGOrithm is the header
    return token 

# depend function is depend on another fucntion 
def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials 
    try:
        payload = jwt.decode(token,JWT_SECRET_KEY,algorithms=[JWT_ALGORITHM])
        return {
            "user_id" : int(payload["sub"]),
            "username": payload["username"]
        }

    except jwt.ExpiredSignatureError:
        raise HTTPException (status_code= 401 ,detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

class RegisterData(BaseModel):
    username : str
    email : EmailStr
    password : str
    confirm_password :str



class LoginData(BaseModel):
    email :EmailStr
    password:str

class ForgotPasswordData(BaseModel):
    email:EmailStr

class ResetPasswordData(BaseModel):
    email:EmailStr
    code :str
    new_password :str


@app.get("/")
def home():
    return {"message" :"Welcom to APAT!"}



@app.post("/register")
def registor(user:RegisterData):
    if not user.username.strip() or not user.email.strip() or not user.password.strip():
        raise HTTPException(status_code=400, detail="All fields are required")
    if len(user.password.encode("utf-8")) > 72:
        raise HTTPException(status_code=400, detail="Password must be 72 characters or fewer")
    if user.password != user.confirm_password:
        # calling httpexception class and since we are manually raising exception we use raise keyowrd 
        raise HTTPException(status_code=400 ,detail="Password do not match")
    #creating an connection object here 
    conn = get_db_connection() 

    cursor = conn.cursor()

# why no except block here? because let the fastapi handle the error

    try:
        cursor.execute("SELECT * FROM USERS WHERE EMAIL= %s",(user.email,))
        if cursor.fetchone():
            raise HTTPException(status_code=400,detail="Email already registered")

        cursor.execute("SELECT * FROM USERS WHERE USERNAME = %s",(user.username,))
        if cursor.fetchone():
            raise HTTPException(status_code=400 , detail="Username already taken")
    
        hashed_password =bcrypt.hashpw(user.password.encode("utf-8"),bcrypt.gensalt()).decode("utf-8")
        #here we are hashing the password , the bycrypt.hashpw(takes two argument)
        # .encode("utf-8") is encoding our password (converting) into raw binary bits
        # the gensalt is generating random salt (random data)
        # the hashpw takes both and makes a mixture

        #here we are use .decode we are not decypting we are just changing it to standard txt(str) from standard bytey

            #insert into mysol and save this       
        cursor.execute(
            "INSERT INTO USERS(USERNAME,EMAIL, PASSWORD_HASH) VALUES (%s,%s,%s)",
            (user.username,user.email,hashed_password)
        )
    
        conn.commit()
        return {"message": f"Account Created Succesfully for {user.username}"}
    finally:
        cursor.close()
        conn.close()
    

    
@app.post("/login")
def login(user: LoginData):
    conn = get_db_connection()
    cursor = conn.cursor()

    # CHANGE 1: Wrap the DB query in try...finally so cursor and conn always close,
    # even if cursor.execute() throws an unexpected MySQL error.
    try:
        cursor.execute("SELECT ID, USERNAME, PASSWORD_HASH FROM USERS WHERE EMAIL=%s", (user.email,))
        result = cursor.fetchone()
    finally:
        cursor.close()
        conn.close()

    # CHANGE 2: Check len(user.password.encode("utf-8")) <= 72 before bcrypt.checkpw().
    # Newer versions of bcrypt raise a ValueError (500 crash) if someone enters > 72 bytes.
    if (
        result
        and len(user.password.encode("utf-8")) <= 72
        and bcrypt.checkpw(user.password.encode("utf-8"), result[2].encode("utf-8"))
    ):
        user_id = result[0]
        user_name = result[1]
        token = create_access_token(user_id, user_name)
        return {
            "message": f"welcome back {result[1]}! Login Successful.",
            "access_token": token,
            "token_type": "bearer"
        }
    else:
        raise HTTPException(status_code=401, detail="Invalid email or Password")

  

@app.post("/forgot-password")
def forgot_password(user:ForgotPasswordData):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT ID FROM USERS WHERE EMAIL =%s",(user.email,))
        if not cursor.fetchone():
            raise HTTPException(status_code=404,detail="Email not Found")
        

        
        otp = str(random.randint(100000,999999))
        expires_at = datetime.now() + timedelta(minutes=5)
        cursor.execute("UPDATE USERS SET RESET_CODE =%s,RESET_EXPIRES_AT=%s WHERE EMAIL = %s",(otp,expires_at,user.email))
        conn.commit()

  #frist insert the reset_code to mySql then send (what if python rejects the reset_code)
  #and we send the code to the user 
  # at the time of reset password backend will check by  looking into mqsql table the reset_code 
  #and the matched code 


        send_otp_email(user.email,otp)
     #called the email function here to send the reset_code to the user

        return{"message" :"OTP send to your email"}
    finally:
            cursor.close()
            conn.close()


    


@app.post("/reset-password")
def reset_password(user:ResetPasswordData):
    conn = get_db_connection()       
    cursor = conn.cursor()

    try:
        cursor.execute(
            "SELECT RESET_CODE,RESET_EXPIRES_AT  FROM USERS WHERE EMAIL = %s",
            (user.email,)
        )

        result = cursor.fetchone()
        if result is None:
            raise HTTPException(status_code=404, detail="Email not found")
        
        if result[0] is None or result[0] != user.code:
            raise HTTPException(status_code=400,detail="Invalid OTP")

        if result[1] is None or datetime.now() > result[1]:
            cursor.execute(
                "UPDATE USERS SET RESET_CODE = NULL , RESET_EXPIRES_AT = NULL WHERE EMAIL =%s",
                (user.email,))
            conn.commit()
            raise HTTPException(status_code=400, detail="OTP has expired. Please request a new one.")
        
        new_hash = bcrypt.hashpw(
            user.new_password.encode("utf-8"),bcrypt.gensalt()
                ).decode("utf-8")

        cursor.execute(
            "UPDATE USERS SET PASSWORD_HASH  =%s, RESET_CODE =NULL,RESET_EXPIRES_AT = NULL WHERE EMAIL=%s",
            (new_hash,user.email))
        conn.commit()
        return{ "message":"Password reset Successful"}
    finally:
       
        cursor.close()
        conn.close()
        

# just for testing 

@app.get("/profile")
def get_profile(current_user: dict = Depends(get_current_user)):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT ID , USERNAME , EMAIL FROM USERS WHERE ID =%s",
            (current_user["user_id"],)
        )
        result = cursor.fetchone()
        if not result:
            raise HTTPException(status_code=404, detail="User not found")

        return {
            "id" : result[0],
            "username" : result[1],
            "email" : result[2]
        }
    finally:
        cursor.close()
        conn.close()


@app.post("/ingest/file")
async def ingest_file(file:UploadFile = File(...), current_user:dict = Depends(get_current_user),):
    user_id = int(current_user["user_id"])
    image_bytes = await file.read()

    metadata = process_ingested_image(
        image_bytes= image_bytes,
        content_type=file.content_type,
        filename = file.filename,
    )
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT SCANID, CREATED_AT FROM SCANS WHERE USER_ID = %s AND SHA256_HASH=%s",(user_id,metadata["sha256_hash"]),
        )
        existing_scan = cursor.fetchone()

        if existing_scan:
            raise HTTPException(
                status_code= 409,
                detail=f"Duplicate image detected :you already  Scanned this image(Scan ID #{existing_scan[0]}).",

            )
        cursor.execute(
            """
            INSERT INTO SCANS (USER_ID, SHA256_HASH, FILENAME, IMAGE_FORMAT, DIMENSIONS , FILE_SIZE_KB)
            VALUES (%s,%s,%s,%s,%s,%s)
            """,
            (
                user_id,
                metadata["sha256_hash"],
                metadata["filename"],
                metadata["format"],
                metadata["dimensions"],
                metadata["size_kb"],
            ),
        )
        conn.commit()
        scan_id = cursor.lastrowid
    finally:
        cursor.close()
        conn.close()

    return {
        "message":"Image verified , hashed and ingested successfully.",
        "scan_id":scan_id,
        "ingested_by":current_user["username"],
        "metadata": metadata,
    }
