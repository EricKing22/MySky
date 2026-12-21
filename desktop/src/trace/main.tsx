import React from "react";
import { createRoot } from "react-dom/client";
import { TraceApp } from "./TraceApp";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <TraceApp />
  </React.StrictMode>,
);
