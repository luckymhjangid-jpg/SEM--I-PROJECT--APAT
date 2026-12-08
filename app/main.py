from fastapi import FastAPI
from pydantic import BaseModel #sets the expected json paraments 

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
from datetime import datetime,timedelta

load_dotenv() #actually loads the key value pair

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
def login(user:LoginData):
    conn = get_db_connection()
    cursor = conn.cursor()
    #using the checkpw from (it also takes two arugments) bcrypt that extracts the salt from the hashed password
    # and encode the user given password and then compares both
    
    #fetch the saved password from the user
    
    cursor.execute("SELECT USERNAME , PASSWORD_HASH FROM USERS WHERE EMAIL=%s",(user.email,))
    result = cursor.fetchone()
    cursor.close()
    conn.close()
    if result and bcrypt.checkpw(user.password.encode("utf-8"),result[1].encode("utf-8")):
        return {"message":f"welcome back {result[0]}! Login Successful."}
    else:
        raise HTTPException(status_code=401,detail="Invalid email or Password")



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
        cursor.execute(
        "UPDATE USERS SET RESET_CODE =%s,SET RESET_EXPIRES_AT=%s WHERE EMAIL = %s",
        (otp,user.email)
    )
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
                "UPDATE USERS  SET RESET_CODE = NULL , RESET_EXPIRES_AT = NULL WHERE EMAIL =%s",
                (user.email,)
            )
            conn.commit()
            raise HTTPException(status_code=400, detail="OTP has expired. Please request a new one.")
        
        new_hash = bcrypt.hashpw(
            user.new_password.encode("utf-8"),bcrypt.gensalt()
                ).decode("utf-8")

        cursor.execute(
            "UPDATE USERS SET PASSWORD_HASH  =%s, RESET_CODE =NULL  RESET_EXPIRES_AT = NULL WHERE EMAIL=%s",
            (new_hash,user.email)
            )
        conn.commit()
        return{ "message":"Password reset Successful"}
    finally:
       
        cursor.close()
        conn.close()
        
