import { useId } from "react";
import { useT } from "../i18n";
import Dialog from "./Dialog";

interface Props {
  title: string;
  message: string;
  confirmLabel: string;
  onClose: () => void;
  onConfirm: () => void;
}

export default function ConfirmDialog({ title, message, confirmLabel, onClose, onConfirm }: Props) {
  const t = useT();
  const messageId = useId();

  return (
    <Dialog title={title} describedBy={messageId} onClose={onClose}>
      <p id={messageId} className="confirm-message">{message}</p>
      <footer className="actions dialog-actions">
        <button type="button" className="plain" onClick={onClose}>{t("action.cancel")}</button>
        <button type="button" onClick={onConfirm}>{confirmLabel}</button>
      </footer>
    </Dialog>
  );
}
