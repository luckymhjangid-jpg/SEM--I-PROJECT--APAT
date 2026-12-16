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

