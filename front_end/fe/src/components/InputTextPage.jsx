import React, { useState } from "react";

const InputTextPage = () => {
  const [text, setText] = useState("");
  const [prediction, setPrediction] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text) return;

    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text }),
      });

      if (!response.ok) {
        const errText = await response.text();
        console.error("Backend error:", errText);
        setPrediction("Backend error: see console");
        return;
      }

      const data = await response.json();
      setPrediction(data.language); // <-- chú ý: key 'language' phải match backend
    } catch (err) {
      console.error("Error calling API:", err);
      setPrediction("Error calling API");
    }
  };

  return (
    <div style={{ padding: "20px", maxWidth: "500px", margin: "auto" }}>
      <h2>Text Language Predictor</h2>
      <form onSubmit={handleSubmit}>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter text here..."
          rows={4}
          style={{ width: "100%", marginBottom: "10px" }}
        />
        <button type="submit">Predict</button>
      </form>
      {prediction && (
        <div style={{ marginTop: "20px" }}>
          <strong>Prediction:</strong> {prediction}
        </div>
      )}
    </div>
  );
};

export default InputTextPage;
