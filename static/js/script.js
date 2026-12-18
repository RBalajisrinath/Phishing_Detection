document.addEventListener('DOMContentLoaded', function() {
    const predictBtn = document.getElementById('predictBtn');
    const urlInput = document.getElementById('urlInput');
    
    if (predictBtn && urlInput) {
        predictBtn.addEventListener('click', function() {
            const url = urlInput.value.trim();
            
            if (!url) {
                alert('Please enter a URL');
                return;
            }
            
            // Show loading state
            predictBtn.disabled = true;
            predictBtn.textContent = 'Predicting...';
            
            // Make API request
            fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ url: url })
            })
            .then(response => {
                if (!response.ok) {
                    throw new Error(`HTTP error! status: ${response.status}`);
                }
                return response.json();
            })
            .then(data => {
                // Store result in sessionStorage for result page
                sessionStorage.setItem('predictionResult', JSON.stringify(data));
                // Redirect to result page
                window.location.href = '/result';
            })
            .catch(error => {
                console.error('Error:', error);
                alert('Error making prediction: ' + error.message);
                predictBtn.disabled = false;
                predictBtn.textContent = 'Predict';
            });
        });
        
        // Allow Enter key to trigger prediction
        urlInput.addEventListener('keypress', function(event) {
            if (event.key === 'Enter') {
                predictBtn.click();
            }
        });
    } else {
        console.error('Could not find predictBtn or urlInput elements');
    }
});
