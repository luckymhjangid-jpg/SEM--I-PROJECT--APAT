from fastapi import FastAPI
from pydantic import BaseModel
import bcrypt
import mysql.connector
from fastapi.middleware.cors import CORSMiddleware
import random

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

class RegisterData(BaseModel):
    username : str
    email : str
    password : str
    confirm_password :str



class LoginData(BaseModel):
    email :str
    password:str

class ForgotPasswordData(BaseModel):
    email:str

class ResetPasswordData(BaseModel):
    email:str
    code :str
    new_password :str


@app.get("/")
def home():
    return {"message" :"Welcom to APAT!"}

@app.post("/register")
def registor(user:RegisterData):
    if user.password != user.confirm_password:
        return {"error":"Password do not match"}
    #making an object from
    conn = get_db_connection() 
    cursor = conn.cursor()

    cursor.execute("SELECT ID FROM USERS WHERE USERNAME = %s OR EMAIL =%s",(user.username,user.email))
    if cursor.fetchone():
        cursor.close()
        conn.close()
        return {"error" : "Username  or email already exist"}
    else:


        #here we are hashing the password , the bycrypt.hashpw(takes two argument)
        # .encode("utf-8") is encoding our password (converting) into raw binary bits
        # the gensalt is generating random salt (random data)
        # the hashpw takes both and makes a mixture

        #here we are use .decode we are not decypting we are just changing it to standard txt(str) from standard bytes
      
        hashed_password =bcrypt.hashpw(user.password.encode("utf-8"),bcrypt.gensalt()).decode("utf-8")
            #insert into mysol and save this       
        cursor.execute(
            "INSERT INTO USERS(USERNAME,EMAIL, PASSWORD_HASH) VALUES (%s,%s,%s)",
            (user.username,user.email,hashed_password)
        )
        conn.commit()
        cursor.close()
        conn.close()

        return{"message":f"Account created Succesfully for {user.username}"}
    
    
@app.post("/login")
def login(user:LoginData):
    conn = get_db_connection()
    cursor = conn.cursor()
    #using the checkpw from (it also takes two arugments) bcrypt that extracts the mixutre from the hashed password
    # and encode the user given password and also compare 
    
    #fetch the saved password from the user
    cursor.execute("SELECT USERNAME , PASSWORD_HASH FROM USERS WHERE EMAIL=%s",(user.email,))
    result = cursor.fetchone()
    cursor.close()
    conn.close()
    if result and bcrypt.checkpw(user.password.encode("utf-8"),result[1].encode("utf-8")):
        return {"message":f"welcome back {result[0]}! Login Successful."}
    else:
        return {"error":f"Invalid username or password"}

@app.post("/forgot-password")
def forgot_password(user:ForgotPasswordData):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT ID FROM USERS WHERE EMAIL =%s",(user.email,))
    if not cursor.fetchone():
        cursor.close()
        conn.close()
        return {"error":"Email not found"}
    otp = str(random.randint(100000,999999))
    cursor.execute(
        "UPDATE USERS SET RESET_CODE =%s WHERE EMAIL = %s",
        (otp,user.email)
    )
    conn.commit()
    cursor.close()
    conn.close()


    return {"message" : "6-digit reset code generated"}


@app.post("/reset-password")
def reset_password(user:ResetPasswordData):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT RESET_CODE FROM USERS WHERE EMAIL = %s",
        (user.email,)
    )

    result = cursor.fetchone()
    if not result or result[0] is None or result[0] != user.code:
        cursor.close()
        conn.close()
        return{"error":"Invalid reset code"}

    new_hash = bcrypt.hashpw(
        user.new_password.encode("utf-8"),bcrypt.gensalt()
    ).decode("utf-8")

    cursor.execute(
        "UPDATE USERS SET PASSWORD_HASH  =%s, RESET_CODE =NULL  WHERE EMAIL=%s",
        (new_hash,user.email)
    )
    conn.commit()
    cursor.close()
    conn.close()
    return{ "message":"Password reset Successful"}
