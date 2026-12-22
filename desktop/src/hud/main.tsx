import React from "react";
import { createRoot } from "react-dom/client";
import "../shared/motion.css";
import { HudApp } from "./HudApp";
import "./styles.css";

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(<HudApp />);
}
