from fastapi import FastAPI
from pydantic import BaseModel
import bcrypt
import mysql.connector

app = FastAPI()
def get_db_connection():

    return mysql.connector.connect(
        host = "localhost", # tell python that mysql is on local host
        user = "root",
        password = "root",
        database ="APAT_DB"
    )

class UserData(BaseModel):
    username :str
    password :str
@app.get("/")
def home():
    return {"message" :"Welcom to APAT!"}

@app.post("/register")
def registor(user:UserData):
    #making an object from
    conn = get_db_connection() 
    cursor = conn.cursor()

    cursor.execute("SELECT ID FROM USERS WHERE USERNAME = %s",(user.username,))
    if cursor.fetchone():
        cursor.close()
        conn.close()
        return {"message" : "Username already exist"}
    else:


        #here we are hashing the password , the bycrypt.hashpw(takes two argument)
        # .encode("utf-8") is encoding our password (converting) into raw binary bits
        # the gensalt is generating random salt (random data)
        # the hashpw takes both and makes a mixture

        #here we are use .decode we are not decypting we are just changing it to standard txt(str) from standard bytes
      
        hashed_password =bcrypt.hashpw(user.password.encode("utf-8"),bcrypt.gensalt()).decode("utf-8")
            #insert into mysol and save this       
        cursor.execute(
            "INSERT INTO USERS(USERNAME, PASSWORD_HASH) VALUES (%s,%s)",
            (user.username,hashed_password)
        )
        conn.commit()
        cursor.close()
        conn.close()

        return{"message":f"Account created Succesfully for {user.username}"}
    
    
@app.post("/login")
def login(user:UserData):
    conn = get_db_connection()
    cursor = conn.cursor()
    #using the checkpw from (it also takes two arugments) bcrypt that extracts the mixutre from the hashed password
    # and encode the user given password and also compare 
    
    #fetch the saved password from the user
    cursor.execute("SELECT PASSWORD_HASH FROM USERS WHERE USERNAME =%s",(user.username,))
    result = cursor.fetchone()
    cursor.close()
    conn.close()

    if result and bcrypt.checkpw(user.password.encode("utf-8"),result[0].encode("utf-8")):
        return {"message":f"welcome back {user.username}! Login Successful."}
    else:
        return {"error":f"Invalid username or password"}

