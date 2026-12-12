const BASE_URL = "http://127.0.0.1:8000";

async function testBackend() {
    const response = await fetch(`${BASE_URL}/`);
    const data = await response.json();

    const outputBox = document.getElementById("output");
    outputBox.textContent = data.message;
}

async function  registerUser() {
    const username = document.getElementById("reg-username").value;
    const email = document.getElementById("reg-email").value;
    const password = document.getElementById("reg-password").value;
    const confirmPassword = document.getElementById("reg-confirm").value;

    const userData = {
        username :username,
        email :email,
        password:password,
        confirm_password:confirmPassword
    }

    const response = await fetch(`${BASE_URL}/register`,{
        method :"POST",
        headers:{
            "Content-Type":"application/json"
        },
        body:JSON.stringify(userData)
    });
    const data =await response.json();
    const msgbox = document.getElementById("reg-message");

    if (response.ok){
        msgbox.textContent = data.message;
    }
    else if (Array.isArray(data.detail)){
        msgbox.textContent = `${data.detail[0].loc[1]}: ${data.detail[0].msg}`;
    }
    else{
        msgbox.textContent =data.detail
    }
}


async function loginUser(){
    const email = document.getElementById("login-email").value;
    const password = document.getElementById("login-password").value;

    const loginData = {
        email:email,
        password:password
    };

    const response = await fetch(`${BASE_URL}/login`,{
        method:"POST",
        headers:{
            "Content-Type":"application/json"
        },
        body:JSON.stringify(loginData)
    });

    const data = await response.json();
    const msgbox = document.getElementById("login-message");

    if(response.ok){
        localStorage.setItem("access_token",data.access_token);
        msgbox.textContent = data.message;
    }
    else if (Array.isArray(data.detail)){
        msgbox.textContent = `${data.detail[0].loc[1]}:${data.detail[0].msg}`;
    }
    else{
        msgbox.textContent = data.detail;
    }
}

async function getProfile() {
    const outputBox = document.getElementById("profile-output");
    const token = localStorage.getItem("access_token");

    if(!token){
        outputBox.textContent ="No token found .Please log in first..";
        return;
    }

    const response = await fetch (`${BASE_URL}/profile`,{
        method :"GET",
        headers:{
            "Authorization" :`Bearer ${token}`
        }
    });

    const data = await response.json();

    if (response.ok){
        outputBox.textContent = `ID:${data.id}| Username: ${data.username}|Email:${data.email}`;
    }
    else if(Array.isArray(data.detail)) {
        outputBox.textContent = `${data.detail[0].loc[1]}:${data.detail[0].msg}`;
    }
    else{
        outputBox.textContent = data.detail
    }
}

function logoutUser(){
    localStorage.removeItem("access_token");
    document.getElementById("profile-output").textContent = "Logged out. Token removed.";
}


async function forgotPassword(){
    const email = document.getElementById("forgot-email").value
    const msgbox = document.getElementById("forgot-message");
    msgbox.textContent = "Sending OTP...."

    const response = await fetch(`${BASE_URL}/forgot-password`,{
        method :"POST",
        headers :{
            "Content-Type":"application/json"
        },
        body:JSON.stringify({email:email})
    });

    const data  = await response.json();
    if (response.ok){
        msgbox.textContent = data.message;
    }
    else if(Array.isArray(data.detail)){
        msgbox.textContent = `${data.detail[0].loc[1]}:${data.detail[0].msg}`;
    }
    else{
        msgbox.textContent = data.detail;
    }
}

async function resetPassword() {
    const email = document.getElementById("reset-email").value;
    const code =document.getElementById("reset-code").value;
    const newPassword = document.getElementById("reset-new-password").value;

    const resetData = {
        email :email,
        code : code,
        new_password :newPassword
    };
    const response = await fetch(`${BASE_URL}/reset-password`,{
        method :"POST",
        headers :{
            "Content-Type":"application/json"
        },
        body:JSON.stringify(resetData)
    });
    

    const data = await response.json();
    const msgbox = document.getElementById("reset-message");

    if (response.ok){
        msgbox.textContent = data.message;
    } else if(Array.isArray(data.detail)){
        msgbox.textContent = `${data.detail[0].loc[1]}:${data.detail[0].msg}`;
    }
    else{
        msgbox.textContent = data.detail;
    }
}