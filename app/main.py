from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI()
users = {}
class UserData(BaseModel):
    username :str
    password :str

@app.get("/")
def home():
    return {"Welcom to APAT!"}

@app.post("/registor")
def registor(user:UserData):
    if user.username in users:
        return {"message":"username already exists"}
    else:
        users[user.username] = user.password
        return{"message":f"Account created Succesfully for {user.username}"}
    
    
@app.post("/login")
def login(user:UserData):
    if user.username in users and users[user.username] == user.password:
        return {"message":f"welcome back {user.username}! Login Successful."}
    else:
        return {"error":f"Invalid username or password"}

