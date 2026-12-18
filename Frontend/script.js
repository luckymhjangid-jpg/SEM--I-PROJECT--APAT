const SERVER_URL ="http://127.0.0.1:8000";

function getErrorText(data,defaultText){
    if(!data || !data.detail){
        return defaultText;
    }

  
    if(typeof data.detail ==="string"){
        return data.detail
    }

    //if fastapi sent a list of form validation errors  , read the frist one 
    if(Array.isArray(data.detail)){
        const firstError = data.detail[0];
        const fieldName = firstError.loc[firstError.loc.length-1];
        return '${fieldName}: ${firstError.msg}';
    }

    // 
    return defaultText; 
}

function showMessage(boxId,text,isError){
    const box = document.getElementById(boxId);
    box.textContent = text;
    box.classList.remove("hidden");

    if (isError === true){
        box.classList.add("error");
    }
    else{
        box.classList.remove("error");
    }
}

function showTab(tabName){
    const islogin = tabName ==="login";
    
    document.getElementById("tablogin").classList.toggle("active",islogin)
    document.getElementById("tabRegister").classList.toggle("active",!islogin)

    document.getElementById("loginForm").classList.toggle("hidden",!islogin);
    document.getElementById("registerForm").classList.toggle("hidden",islogin);

    document.getElementById("authEndpointTag").textContent = islogin ? "POST/login":"POST/register";
    document.getElementById("authFeedback").classList.add("hidden");

}
function openForgotPopup(){
    document.getElementById("resetModal").classList.add("open");
    showOtpStep1();
}
function closeForgotPopup(){
    document.getElementById("resetModal").classList.remove("open");
    document.getElementById("resetFeedback").classList.add("hidden");

}
function showOtpStep1(){
    document.getElementById("forgotStep2").classList.add("hidden");
    document.getElementById("forgotStep1").classList.remove("hidden");
    document.getElementById("step2Pill").classList.remove("active");
    document.getElementById("step1Pill").classList.add("active");
}

async function  registerUser(event) {
    event.preventDefault();
    const username = document.getElementById("regUsername").value.trim();
    const email = document.getElementById("regEmail").value.trim();
    const password = document.getElementById("regPassword").value;
    const confirmPassword = document.getElementById("regConfirmPassword").value;

    if(password != confirmPassword){
        showMessage("authFeeback","Password do not match.",true);
        return;
    }

    const response = await fetch(`${SERVER_URL}/register`,{
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({
            username:username,
            email:email,
            password:password,
            confirm_password :confirmPassword,

        }),

    });

    const data = await response.json();
    if (response.ok){
        document.getElementById("loginEmail").value = email;
        showMessage("authFeedback",data.message,false);
    }
    else{
        showMessage("authFeedback",getErrorText(data,"Registered failed "),true)

    }
}

async function loginUser(event) {
    event.preventDefault();
    const email =document.getElementById("loginEmail").value.trim();
    const password = document.getElementById("loginPassword").value;

const response = await fetch(`${SERVER_URL}/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      email: email,
      password: password,
    }),
  });

  const data  = await response.json();
  if(response.ok){
    localStorage.setItem("access_token",data.access_token);
    await openWorkspace(email);
  }
  else{
    showMessage("authFeedback",getErrorText(data,"Invalid email or Password"),true);
  }
}

async function openWorkspace(fallbackEmail) {
    const token = localStorage.getItem("access_token");
    let displayText = fallbackEmail;
    
    if (token){
        const response = await fetch(`${SERVER_URL}/profile`,{
            method :"GET",
            headers:{Authorization:`Bearer ${token}`},

        });
    
        if (response.ok){
            const profile = await response.json();
            displayText = `${profile.username}(${profile.email})`;

        }
    }
    document.getElementById("userEmailDisplay").textContent =displayText;
    document.getElementById("userAvatar").textContent = displayText.charAt(0).toUpperCase();

}

function logoutUser(){
    localStorage.removeItem("access_token");
    document.getElementById("workspaceView").classList.add("hidden");
    document.getElementById("authView").classList.remove("hidden")

}

async function  sendResetOtp(event) {
    event.preventDefault();
    const email = document.getElementById("resetEmail").value.trim();
    showMessage("resetFeedback","Sending 6-digit OTP to your Email...",false
    );

    const response = await fetch(`${SERVER_URL}/forgot-passoword`,{
        method : "POST",
        headers :{"Content-Type":"application/json"},
        body:JSON.stringify({email:email}),
    });
    const data = await response.json();

    if (response.ok){
        document.getElementById("sentEmailDisplay").textContent = email;
        document.getElementById("forgotStep1").classList.add("hidden");
        document.getElementById("forgotStep2").classList.remove("hidden");
        document.getElementById("step1Pill").classList.remove("acitive");
        document.getElementById("step2Pill").classList.add("active");
        showMessage("resetFeeback", data.message,false);
    }
    else{
        showMessage("resetFeedback",getErrorText(data,"Could not send OTP"),true);
    }
}

async function verifyOtpAndReset(event){
    event.preventDefault();

    const email = document.getElementById("resetEmail").value.trim();
    const newPassword = document.getElementById("newResetPassword").value;

    const otpBoxes = document.querySelectorAll(".otp-input");
    let code = "";
    for (let i =0 ; i< otpBoxes.length; i++){
        code = code + otpBoxes[i].value;
    }

    const response = await fetch(`${SERVER_URL}/reset-password`,{
        method :"POST",
        headers:{"Content-Type":"application/json"},
        body: JSON.stringify({
            email :email,
            code :code,
            new_password:newPassword,
        }),

    });
    const  data  = await response.json();
    if (response.ok){
        showMessage("resetFeedback",data.message,false);
        setTimeout(closeForgotPopup,1500);
    }else{
        showMessage("resetFeedback",getErrorText(data,"OTP verification failed"), true);
    }
}
async function  sendImageToServer(imageFile,howItWasAdded) {
    const token = localStorage.getItem("access_token");
    const statusLine = document.getElementById("ingestStatusMsg");

    if(!token){
        statusLine.textContent = "Please Login in first before uploading an image.";
        statusLine.classList.remove("hidden","success");
        statusLine.classList.add("error");
        return;
    }

    const previewImg = document.getElementById("originalPreview");
    previewImg.src= URL.createObjectURL(imageFile);
    previewImg.classList.remove("hidden");
    document.getElementById("originalPlaceholder").classList.add("hidden");


  statusLine.textContent = `Checking & hashing image(${howItWasAdded}).....`;
  statusLine.classList.remove("hidden","error","success");

  document.getElementById("verdictTitle").textContent = "Validating in RAM...";
  const formData = new FormData();
  formData.append("file", imageFile);



  const response = await fetch(`${SERVER_URL}/ingest/file`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
    body: formData,
  });

  const result = await response.json();

  if (response.ok) {
    const info = result.metadata;

    // Fill in the size and dimensions below the image preview
    document.getElementById("origSizeLabel").textContent = `FILE SIZE: ${info.size_kb} KB`;
    document.getElementById("origDimLabel").textContent = `DIMENSIONS: ${info.dimensions}`;

    // Fill in all 5 rows of the Forensic Metadata table on the right
    document.getElementById("scanIdVal").textContent = `#${result.scan_id}`;
    document.getElementById("inputSourceVal").textContent = howItWasAdded;
    document.getElementById("filenameVal").textContent = info.filename;
    document.getElementById("formatModeVal").textContent = `${info.format} (${info.color_mode})`;
    document.getElementById("sha256Val").textContent = `${info.sha256_hash.slice(0, 18)}...`;

    // Update the big status title and turn the status line green
    document.getElementById("verdictTitle").textContent = `Ingested (Scan #${result.scan_id})`;
    statusLine.textContent = result.message;
    statusLine.classList.add("success");
  } else {
   
    document.getElementById("verdictTitle").textContent = "Rejected / Duplicate";
    statusLine.textContent = getErrorText(result, "Image upload failed");
    statusLine.classList.add("error");
  }
}

