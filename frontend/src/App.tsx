import { Route, Routes } from "react-router-dom";

import Layout from "./components/Layout";
import About from "./pages/About";
import Analyse from "./pages/Analyse";
import ChangeStudio from "./pages/ChangeStudio";
import Evaluation from "./pages/Evaluation";
import History from "./pages/History";
import Live from "./pages/Live";
import ModelStatus from "./pages/ModelStatus";
import Watch from "./pages/Watch";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Analyse />} />
        <Route path="change" element={<ChangeStudio />} />
        <Route path="live" element={<Live />} />
        <Route path="watch" element={<Watch />} />
        <Route path="history" element={<History />} />
        <Route path="models" element={<ModelStatus />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="about" element={<About />} />
        <Route path="*" element={<Analyse />} />
      </Route>
    </Routes>
  );
}
