document.getElementById('upload-button').addEventListener('click', async () => {
    const fileInput = document.getElementById('audio-file-input');
    const resultsSection = document.getElementById('results-section');
    const audioFile = fileInput.files[0];

    // Make sure a file has been selected
    if (!audioFile) {
        resultsSection.textContent = 'Please select an audio file first.';
        return;
    }

    resultsSection.textContent = 'Analyzing...';

    // Create a FormData object to hold the file data
    const formData = new FormData();
    formData.append('audio', audioFile); // 'audio' is the key your Flask backend expects

    try {
        // Send the POST request to your Flask backend
        const response = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST', // This is the crucial part for a POST request
            body: formData  // The file is sent in the body of the request
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || 'Network response was not ok');
        }

        const data = await response.json();

        // Update the page with the result from the backend
        if (data.predicted_class === "Human Speech") {
             resultsSection.innerHTML = `
                <h3>Prediction: Human Speech</h3>
                <p>Please upload a cat meow.</p>
            `;
        } else {
            resultsSection.innerHTML = `
                <h3>Prediction: ${data.predicted_class}</h3>
                <p><strong>Message:</strong> ${data.message}</p>
                <p><strong>Suggestion:</strong> ${data.suggestion}</p>
            `;
        }

    } catch (error) {
        resultsSection.textContent = 'Error: Could not analyze the file.';
        console.error('Error:', error);
    }
});