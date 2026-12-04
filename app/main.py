from fastapi import FastAPI
from pydantic import BaseModel
import bcrypt
import mysql.connector

app = FastAPI()
def get_db_connection():

    return mysql.connector.connect(
        host = "local host", # tell python that mysql is on local host
        user = "",
        password = "",
        database ="APAT_DB"
    )

class UserData(BaseModel):
    username :str
    password :str
@app.get("/")
def home():
    return {"Welcom to APAT!"}

@app.post("/register")
def registor(user:UserData):
    conn = get_db_connection
    cursor = conn.cursor()
    if cursor.exe
    else:

        #here we are hashing the password , the bycrypt.hashpw(takes two argument)
        # .encode("utf-8") is encoding our password (converting) into raw binary bits
        # the gensalt is generating random salt (random data)
        # the hashpw takes both and makes a mixture


        hashed_password = bcrypt.hashpw(user.password.encode("utf-8"),bcrypt.gensalt())
        users[user.username] = hashed_password
        return{"message":f"Account created Succesfully for {user.username}"}
    
    
@app.post("/login")
def login(user:UserData):

    #using the checkpw from (it also takes two arugments) bcrypt that extracts the mixutre from the hashed password
    # and encode the user given password and also compare 
    # 
 
    if user.username in users and bcrypt.checkpw(user.password.encode("utf-8"),users[user.username]):
        return {"message":f"welcome back {user.username}! Login Successful."}
    else:
        return {"error":f"Invalid username or password"}

