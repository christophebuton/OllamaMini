#!/usr/bin/env python3
"""
Ollama Mini : client de chat + configuration, pour PC peu puissant (processeur seul).

Deux onglets (ttk.Notebook) :
  1. « Chat »          : mini interface de discussion avec les modèles Ollama
                         (historique, pièces jointes, gestion des modèles légers).
  2. « Configuration » : installation d'Ollama, taille du contexte, créativité
                         (température) et langue de l'interface.

Particularités de cette version « mini » :
  - Aucun GPU : toutes les requêtes demandent num_gpu = 0 (calcul sur le processeur).
  - Un seul modèle en mémoire à la fois : avant de basculer vers un autre modèle,
    le programme exécute « ollama stop <ancien_modele> » pour libérer la RAM.
  - Catalogue de modèles de 1 à 2 milliards de paramètres (1 à 2 Go).

Nouveautés de la version 0.20 :
  - Interface en trois langues (Français, Español, English), choisie dans
    l'onglet Configuration et appliquée immédiatement. Les textes se trouvent
    dans le fichier ollama_mini_i18n.py (à garder à côté de ce script).
  - Le Chat répond dans la langue de l'interface : une consigne « système » est
    ajoutée à chaque requête (elle n'est pas enregistrée dans les conversations).
  - Onglet Configuration : les deux gros boutons ont la même largeur et leur
    texte tient sur une seule ligne.

Architecture générale :
  - OllamaMini (tk.Tk)       : fenêtre principale, réglages partagés, Notebook,
                               registre des textes traduisibles.
  - ChatTab (ttk.Frame)      : onglet de discussion.
  - ConfigTab (ttk.Frame)    : onglet de configuration.

Principe important : Tkinter n'est PAS thread-safe. Tout ce qui est lent
(réseau, installation, commandes système) s'exécute donc dans un thread
secondaire, et ce thread ne touche jamais directement aux widgets : il passe
par `root.after(0, fonction, *args)` pour que la mise à jour de l'interface
soit exécutée dans le thread principal.
"""

# --- Bibliothèque standard uniquement (aucune dépendance externe obligatoire) ---
import base64           # encodage des images en base64 pour l'API Ollama
import http.client      # requête de chat interruptible (accès à la connexion réseau)
import json             # lecture/écriture des sessions, config et échanges API
import os               # chemins, fichiers, dossiers
import re               # découpage des colonnes de « ollama ps »
import shutil           # shutil.which() : tester si une commande existe
import socket           # coupure de la connexion pour interrompre une réponse
import subprocess       # lancement de commandes système (ollama stop, pkexec...)
import sys              # sys.dont_write_bytecode : pas de dossier __pycache__
import threading        # threads pour ne pas figer l'interface
import tkinter as tk    # interface graphique de base
import urllib.parse     # découpage de OLLAMA_URL (hôte et port)
import urllib.request   # requêtes HTTP vers l'API d'Ollama, sans dépendance
from datetime import datetime               # horodatage des fichiers de session
from tkinter import filedialog, messagebox, ttk  # dialogues, popups, widgets thémés

# Empêche Python de créer un dossier __pycache__ à côté du script (inutile ici et
# source de problèmes de droits d'écriture). À placer AVANT l'import ci-dessous.
sys.dont_write_bytecode = True

# Traductions : fichier ollama_mini_i18n.py placé à côté de ce script
from ollama_mini_i18n import DEFAULT_LANGUAGE, LANGUAGES, set_language, t

# ============================================================================
# CONSTANTES GLOBALES
# ============================================================================

# Dossiers de configuration et de sauvegarde des conversations
# (expanduser transforme "~" en dossier personnel, ex. /home/christophe)
CONFIG_DIR = os.path.expanduser("~/.config/ollama_mini_gui")
DATA_DIR = os.path.join(CONFIG_DIR, "sessions")          # 1 fichier JSON par conversation
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")  # réglages de l'application

# Adresse du serveur Ollama local (port par défaut : 11434)
OLLAMA_URL = "http://127.0.0.1:11434"

# Icône optionnelle, cherchée à côté du script (abspath(__file__) = chemin du script)
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ollama-mini.png")

# Version affichée à droite des onglets (à incrémenter à chaque évolution)
APP_VERSION = "0.20"

# Catalogue des modèles légers (CPU) affiché dans la fenêtre de gestion.
# Les noms sont ceux renvoyés par /api/tags ; leur description (traduite) se trouve
# dans ollama_mini_i18n.py sous la clé « model_desc_<nom> ».
MODEL_NAMES = (
    "llama3.2:1b",
    "qwen2.5:1.5b",
    "qwen2.5-coder:1.5b",
    "deepseek-r1:1.5b",
    "moondream:1.8b",
    "gemma2:2b",
)

# Valeurs proposées dans l'onglet Configuration (les textes sont dans ollama_mini_i18n.py,
# clés « ctx_desc_<valeur> », « temp_name_<valeur> » et « temp_desc_<valeur> »)
CTX_VALUES = (2048, 4096)
TEMP_VALUES = (0.5, 0.7, 1.0)

# Réglages par défaut (complétés/corrigés par load_settings)
DEFAULT_SETTINGS = {
    "last_model": "",                 # dernier modèle sélectionné
    "num_ctx": 2048,                  # taille du contexte (tokens)
    "temperature": 0.7,               # créativité
    "language": DEFAULT_LANGUAGE,     # langue de l'interface et des réponses du Chat
}

# Extensions gérées par la pièce jointe (comparées en minuscules)
TEXT_EXTENSIONS = (".txt", ".md", ".py", ".json")   # contenu collé dans le prompt
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")        # envoyées en base64 (modèles visuels)


# ============================================================================
# FONCTIONS UTILITAIRES (sans interface)
# ============================================================================
def fmt_size(n):
    """Taille lisible en Mo / Go (unités et séparateur décimal selon la langue)."""
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f}".replace(".", t("decimal_sep")) + " " + t("unit_gb")
    return f"{n / 1024 ** 2:.0f} " + t("unit_mb")


def load_settings():
    """Lit settings.json et renvoie un dictionnaire complet et valide."""
    settings = dict(DEFAULT_SETTINGS)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            settings.update(json.load(f))
    except Exception:
        pass  # fichier absent ou corrompu : valeurs par défaut
    # Garde-fous : on ne conserve que les valeurs proposées par l'interface
    if settings.get("num_ctx") not in CTX_VALUES:
        settings["num_ctx"] = DEFAULT_SETTINGS["num_ctx"]
    if settings.get("temperature") not in TEMP_VALUES:
        settings["temperature"] = DEFAULT_SETTINGS["temperature"]
    if settings.get("language") not in LANGUAGES:
        settings["language"] = DEFAULT_SETTINGS["language"]
    return settings


def ps_info():
    """
    Modèles actuellement chargés en mémoire, d'après « ollama ps ».
    Renvoie une liste de dictionnaires {"name", "size", "context"} (liste vide si
    aucun modèle n'est chargé). Les colonnes sont repérées par leur titre
    (NAME, SIZE, CONTEXT...), séparées par au moins deux espaces. Si la commande
    est absente ou muette, on interroge l'API /api/ps (même information).
    """
    if shutil.which("ollama"):
        try:
            out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5).stdout
        except Exception:
            out = ""
        lines = [line for line in out.splitlines() if line.strip()]
        if lines:
            titles = [x.upper() for x in re.split(r"\s{2,}", lines[0].strip())]
            result = []
            for line in lines[1:]:
                row = dict(zip(titles, re.split(r"\s{2,}", line.strip())))
                result.append({
                    "name": row.get("NAME", ""),
                    "size": row.get("SIZE", ""),
                    "context": row.get("CONTEXT", ""),
                })
            return result
    # Repli : l'API renvoie la même chose (context_length selon la version d'Ollama)
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=3) as resp:
            models = json.loads(resp.read().decode()).get("models", [])
        return [{
            "name": m.get("name", ""),
            "size": fmt_size(m["size"]) if m.get("size") else "",
            "context": str(m.get("context_length", "") or ""),
        } for m in models]
    except Exception:
        return []


def stop_model(name):
    """
    Décharge un modèle de la mémoire : « ollama stop <name> ».
    Si la commande est introuvable, on demande la même chose à l'API
    (keep_alive = 0 : « décharge tout de suite »). Renvoie True en cas de succès.
    """
    if shutil.which("ollama"):
        try:
            res = subprocess.run(["ollama", "stop", name], capture_output=True, text=True, timeout=30)
            return res.returncode == 0
        except Exception:
            pass
    try:
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=json.dumps({"model": name, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30):
            return True
    except Exception:
        return False


# ============================================================================
# ONGLET 1 : CHAT AVEC OLLAMA
# ============================================================================
class ChatTab(ttk.Frame):
    """Onglet de discussion : historique à gauche, conversation à droite."""

    def __init__(self, parent, root):
        super().__init__(parent)
        self.root = root  # fenêtre principale (after(), dialogues, réglages partagés)

        # --- État de l'application ---
        self.current_session_id = None          # nom du fichier JSON de la session
        self.chat_history = []                  # messages envoyés/reçus (format API Ollama)
        self.current_model = tk.StringVar(value="")  # variable liée à la liste déroulante
        self.installed_models = []              # modèles présents dans Ollama
        self._saved_model = ""                  # dernier modèle choisi (repris s'il est installé)
        self.sessions_files = []                # fichiers de sessions affichés dans la liste
        self.current_assistant_reply = ""       # réponse en cours de streaming
        self.attached_file_path = None          # pièce jointe en attente d'envoi
        self.generation = None                  # réponse en cours (None = au repos)
        self.loaded_model = None                # dernier modèle utilisé (chargé en RAM)
        self._unload_thread = None              # « ollama stop » en cours, le cas échéant
        # Dernier statut affiché : (clé de traduction, couleur, champs). Mémorisé pour
        # pouvoir le réafficher dans la nouvelle langue quand l'utilisateur en change.
        self._status = ("status_ready", "green", {})

        # Crée le dossier de sauvegarde s'il n'existe pas (sans erreur sinon)
        os.makedirs(DATA_DIR, exist_ok=True)

        # Ordre d'initialisation : interface -> config -> historique
        # (la liste des modèles est demandée par la fenêtre principale, une fois
        #  Ollama éventuellement démarré)
        self._build_ui()
        self._load_config()
        self._load_sessions_list()

    # ------------------------------------------------------------------
    # Construction de l'interface
    # ------------------------------------------------------------------
    def _build_ui(self):
        """Crée le panneau d'historique (gauche) et la zone de chat (droite)."""
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        self._build_history_panel(paned)
        self._build_chat_panel(paned)

    def _build_history_panel(self, paned):
        """Panneau gauche : liste des conversations + boutons « + » et « - »."""
        left = ttk.Frame(paned, width=220)
        paned.add(left, weight=1)  # weight=1 : prend 1/5 de la largeur (le chat a weight=4)

        header = ttk.Frame(left)
        header.pack(fill=tk.X, padx=5, pady=5)

        lbl_title = ttk.Label(header, style="Title.TLabel")
        lbl_title.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.root.bind_text(lbl_title, "conversations")
        ttk.Button(header, text="-", width=3, command=self.delete_current_chat).pack(
            side=tk.RIGHT, padx=2
        )
        ttk.Button(header, text="+", width=3, command=self.start_new_chat).pack(side=tk.RIGHT)

        list_frame = ttk.Frame(left)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))

        scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL)
        # exportselection=False : garde la sélection même si l'on clique ailleurs
        self.lst_sessions = tk.Listbox(
            list_frame, bd=0, highlightthickness=1, exportselection=False,
            yscrollcommand=scroll.set,
        )
        scroll.config(command=self.lst_sessions.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.lst_sessions.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.lst_sessions.bind("<<ListboxSelect>>", self.on_session_select)

    def _build_chat_panel(self, paned):
        """Panneau droit : barre d'outils, zone de messages, saisie."""
        right = ttk.Frame(paned)
        paned.add(right, weight=4)

        # --- Barre supérieure : modèle, gestion, statut ---
        toolbar = ttk.Frame(right)
        toolbar.pack(fill=tk.X, padx=10, pady=5)

        lbl_model = ttk.Label(toolbar, style="Bold.TLabel")
        lbl_model.pack(side=tk.LEFT, padx=(0, 5))
        self.root.bind_text(lbl_model, "model_label")

        # state="readonly" : l'utilisateur choisit dans la liste sans pouvoir taper
        self.model_combo = ttk.Combobox(
            toolbar, textvariable=self.current_model, state="readonly", width=25
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 10))
        # À chaque changement de modèle : on décharge l'ancien (ollama stop) et on mémorise le choix
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)

        btn_models = ttk.Button(toolbar, command=self.open_models_dialog)
        btn_models.pack(side=tk.LEFT, padx=(0, 10))
        self.root.bind_text(btn_models, "manage_models")

        # Étiquette de statut : prend tout l'espace restant de la barre
        self.lbl_status = ttk.Label(toolbar, text="", style="Status.TLabel", foreground="green")
        self.lbl_status.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._render_status()

        # --- Zone d'affichage des messages (tk.Text + ascenseur ttk) ---
        chat_frame = ttk.Frame(right)
        chat_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        chat_scroll = ttk.Scrollbar(chat_frame, orient=tk.VERTICAL)
        self.txt_chat = tk.Text(
            chat_frame, wrap=tk.WORD, state=tk.DISABLED, bg="#ffffff",
            font=("sans-serif", 10), yscrollcommand=chat_scroll.set,
        )
        chat_scroll.config(command=self.txt_chat.yview)
        chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_chat.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Styles de texte selon l'émetteur (les « tags » de tk.Text)
        self.txt_chat.tag_config("user", foreground="#0055AA", font=("sans-serif", 10, "bold"))
        self.txt_chat.tag_config("assistant", foreground="#222222")
        self.txt_chat.tag_config("system", foreground="#888888", font=("sans-serif", 9, "italic"))

        # --- Indicateur de fichier joint ---
        self.lbl_attachment = ttk.Label(right, text="", style="Attach.TLabel", foreground="#006600")
        self.lbl_attachment.pack(anchor=tk.W, padx=10)

        # --- Zone de saisie : trombone, champ de texte, bouton d'envoi ---
        input_frame = ttk.Frame(right)
        input_frame.pack(fill=tk.X, padx=10, pady=10)

        self.btn_attach = ttk.Button(input_frame, text="📎", width=3, command=self.attach_file)
        self.btn_attach.pack(side=tk.LEFT, padx=(0, 5))

        self.entry_msg = ttk.Entry(input_frame, font=("sans-serif", 10))
        self.entry_msg.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.entry_msg.bind("<Return>", lambda e: self.send_message())

        # Un seul bouton : « ↑ » envoie, « ■ » interrompt (voir set_busy)
        self.btn_send = ttk.Button(
            input_frame, text="↑", width=3, style="Send.TButton", command=self.send_message
        )
        self.btn_send.pack(side=tk.RIGHT)

    # ------------------------------------------------------------------
    # Utilitaires d'interface
    # ------------------------------------------------------------------
    def set_status(self, key, color="green", **fields):
        """
        Affiche un message de statut identifié par sa clé de traduction
        (couleur : green / orange / red). `fields` remplit les {champs} du texte.
        """
        self._status = (key, color, fields)
        self._render_status()

    def _render_status(self):
        """Affiche le statut mémorisé dans la langue courante."""
        key, color, fields = self._status
        self.lbl_status.config(text=t(key, **fields), foreground=color)

    def set_busy(self, busy):
        """Pendant une génération : « ■ » à la place de « ↑ », trombone et liste de modèles bloqués."""
        if busy:
            self.btn_send.config(text="■", command=self.stop_generation)
        else:
            self.btn_send.config(text="↑", command=self.send_message)
        self.btn_attach.config(state=tk.DISABLED if busy else tk.NORMAL)
        # Changer de modèle en pleine réponse n'aurait pas de sens
        self.model_combo.config(state="disabled" if busy else "readonly")

    def _append_text(self, text, tag):
        """Ajoute du texte à la fin du chat (la zone est en lecture seule sinon)."""
        self.txt_chat.config(state=tk.NORMAL)    # 1. déverrouille
        self.txt_chat.insert(tk.END, text, tag)  # 2. écrit avec le style voulu
        self.txt_chat.config(state=tk.DISABLED)  # 3. reverrouille
        self.txt_chat.see(tk.END)                # 4. défile jusqu'en bas

    def _clear_chat(self):
        """Efface complètement la zone d'affichage."""
        self.txt_chat.config(state=tk.NORMAL)
        self.txt_chat.delete("1.0", tk.END)  # "1.0" = ligne 1, caractère 0 (début)
        self.txt_chat.config(state=tk.DISABLED)

    def _render_history(self):
        """Réaffiche toute la conversation courante (étiquettes dans la langue courante)."""
        assistant_label = self.current_model.get() or t("assistant")
        self._clear_chat()
        for msg in self.chat_history:
            label = t("you") if msg["role"] == "user" else assistant_label
            self._append_text(f"\n{label}:\n", "user")
            self._append_text(f"{msg.get('content', '')}\n", "assistant")

    def on_language_changed(self):
        """Appelé par la fenêtre principale après un changement de langue."""
        self._render_status()
        self._update_attachment_label()
        # Pas de réaffichage en pleine réponse : on ne perturbe pas le streaming
        if not self.generation and self.chat_history:
            self._render_history()

    # ------------------------------------------------------------------
    # Pièces jointes
    # ------------------------------------------------------------------
    def _update_attachment_label(self):
        """Affiche (ou efface) le nom de la pièce jointe dans la langue courante."""
        if self.attached_file_path:
            name = os.path.basename(self.attached_file_path)
            self.lbl_attachment.config(text=t("attached", name=name))
        else:
            self.lbl_attachment.config(text="")

    def attach_file(self):
        """Ouvre un sélecteur de fichier et mémorise la pièce jointe."""
        file_path = filedialog.askopenfilename(
            title=t("select_file"),
            filetypes=[
                (t("ft_all"), "*.txt *.md *.py *.json *.png *.jpg *.jpeg *.pdf"),
                (t("ft_text"), "*.txt *.md *.py *.json"),
                (t("ft_images"), "*.png *.jpg *.jpeg"),
                (t("ft_pdf"), "*.pdf"),
            ],
        )
        # file_path est une chaîne vide si l'utilisateur annule le dialogue
        if file_path:
            self.attached_file_path = file_path
            self._update_attachment_label()

    def _clear_attachment(self):
        """Oublie la pièce jointe courante."""
        self.attached_file_path = None
        self._update_attachment_label()

    def _read_attachment(self):
        """
        Lit la pièce jointe et renvoie (texte_a_ajouter, liste_images_base64).
        - Images  : encodées en base64 (champ « images » de l'API).
        - Texte   : contenu ajouté au prompt.
        - PDF     : texte extrait via pypdf si disponible.
        """
        text_to_append = ""
        images = []
        path = self.attached_file_path
        if not path:
            return text_to_append, images  # pas de pièce jointe : rien à faire

        name = os.path.basename(path)
        ext = os.path.splitext(path)[1].lower()  # extension en minuscules, ex. ".png"

        try:
            if ext in IMAGE_EXTENSIONS:
                with open(path, "rb") as f:
                    images.append(base64.b64encode(f.read()).decode("utf-8"))

            elif ext in TEXT_EXTENSIONS:
                # errors="ignore" : on saute les caractères illisibles plutôt que de planter
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text_to_append = f"\n\n--- {t('file_content', name=name)} ---\n{f.read()}"

            elif ext == ".pdf":
                try:
                    # Import différé : pypdf est facultatif, le reste marche sans lui
                    import pypdf
                    reader = pypdf.PdfReader(path)
                    pdf_text = "".join(page.extract_text() or "" for page in reader.pages)
                    text_to_append = f"\n\n--- {t('pdf_content', name=name)} ---\n{pdf_text}"
                except ImportError:
                    text_to_append = f"\n\n{t('pdf_no_pypdf', name=name)}"
        except Exception as e:
            messagebox.showerror(t("error_title"), t("cannot_read", name=name, err=e))

        return text_to_append, images

    # ------------------------------------------------------------------
    # Gestion des modèles (téléchargement)
    # ------------------------------------------------------------------
    def open_models_dialog(self):
        """
        Fenêtre modale listant les modèles légers et permettant de les télécharger.
        Elle est modale : la langue ne peut pas changer pendant qu'elle est ouverte,
        les textes sont donc simplement lus avec t() à sa création.
        """
        dlg = tk.Toplevel(self.root)
        dlg.title(t("dlg_title"))
        dlg.geometry("760x560")
        dlg.transient(self.root)  # reste au-dessus de la fenêtre principale
        dlg.grab_set()            # modale : bloque les interactions avec la fenêtre parente

        ttk.Label(dlg, text=t("dlg_header"), style="Bold.TLabel").pack(anchor=tk.W, padx=10, pady=(10, 0))
        ttk.Label(dlg, text=t("dlg_subheader")).pack(anchor=tk.W, padx=10, pady=(2, 6))

        # Bouton « Fermer » et zone de journal packés en premier avec side=BOTTOM :
        # ils gardent leur place même si la fenêtre est redimensionnée.
        ttk.Button(dlg, text=t("close"), command=lambda: close_dialog()).pack(side=tk.BOTTOM, pady=10)

        log_frame = ttk.LabelFrame(dlg, text=t("install_log"))
        log_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(5, 0))
        log_text = tk.Text(
            log_frame, height=8, wrap=tk.NONE, state=tk.DISABLED,
            bg="#1e1e1e", fg="#d4d4d4", font=("Monospace", 9), relief=tk.FLAT,
        )
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=log_text.yview)
        log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        def log_write(text, replace_last=False):
            """Ajoute une ligne au journal (thread principal uniquement).
            replace_last=True remplace la dernière ligne : effet « barre de progression »."""
            if not log_text.winfo_exists():
                return
            log_text.config(state=tk.NORMAL)
            if replace_last:
                log_text.delete("end-2c linestart", "end-1c")
            log_text.insert("end-1c", text + "\n")
            log_text.see(tk.END)
            log_text.config(state=tk.DISABLED)

        # Un seul téléchargement à la fois, pour ne pas mélanger les lignes du journal
        pull_state = {"active": False, "model": None, "cancel": None, "sock": None}

        # Zone défilante : Canvas + Frame intérieure + Scrollbar
        container = ttk.Frame(dlg)
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        canvas = tk.Canvas(container, highlightthickness=0, bg=self.root.cget("bg"))
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        rows_frame = ttk.Frame(canvas)

        rows_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=rows_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def refresh_list():
            """Reconstruit toutes les lignes (une par modèle du catalogue)."""
            for widget in rows_frame.winfo_children():
                widget.destroy()

            for name in MODEL_NAMES:
                row = ttk.Frame(rows_frame, padding=5)
                row.pack(fill=tk.X, expand=True, pady=2)

                installed = name in self.installed_models
                ttk.Label(row, text=name, style="Bold.TLabel", width=20).pack(side=tk.LEFT)
                ttk.Label(
                    row,
                    text=t("installed_tag") if installed else t("not_installed_tag"),
                    foreground="green" if installed else "gray",
                    width=15,
                ).pack(side=tk.LEFT)
                ttk.Label(row, text=t(f"model_desc_{name}"), wraplength=330).pack(
                    side=tk.LEFT, fill=tk.X, expand=True, padx=5
                )

                # Bouton de téléchargement uniquement pour les modèles absents
                if not installed:
                    if pull_state["active"] and pull_state["model"] == name:
                        btn = ttk.Button(row, text=t("stop"), command=lambda: stop_pull())
                    else:
                        btn = ttk.Button(
                            row, text=t("download"),
                            state=tk.DISABLED if pull_state["active"] else tk.NORMAL,
                        )
                        # m=name : fige la valeur de la boucle dans le lambda
                        btn.config(command=lambda m=name: start_pull(m))
                    btn.pack(side=tk.RIGHT)

        def start_pull(model_name):
            """Télécharge un modèle via l'API /api/pull (en streaming), dans un thread."""
            if pull_state["active"]:
                return
            cancel = threading.Event()  # levé par le bouton « ■ Stop »
            pull_state.update(active=True, model=model_name, cancel=cancel, sock=None)
            self.set_status("status_downloading", "orange", model=model_name)
            log_write(f"$ ollama pull {model_name}")
            refresh_list()

            def worker():
                # Thread secondaire : ne touche pas à l'interface directement.
                payload = json.dumps({"name": model_name, "stream": True}).encode("utf-8")
                url = urllib.parse.urlsplit(OLLAMA_URL)
                conn = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
                try:
                    conn.connect()
                    pull_state["sock"] = conn.sock
                    conn.request("POST", "/api/pull", body=payload,
                                 headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    if resp.status != 200:
                        detail = resp.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"HTTP {resp.status} {resp.reason} {detail}")

                    last_digest = None  # digest de la ligne de progression en cours d'affichage
                    for raw in resp:
                        if cancel.is_set():
                            break
                        raw = raw.strip()
                        if not raw:
                            continue
                        data = json.loads(raw.decode("utf-8"))
                        if "error" in data:
                            raise RuntimeError(data["error"])

                        status = data.get("status", "")
                        digest = data.get("digest")
                        total = data.get("total")
                        if digest and total:
                            done = data.get("completed", 0)
                            pct = int(done * 100 / total) if total else 0
                            line = (f"{status} {digest.replace('sha256:', '')[:12]}  "
                                    f"{pct:3d}%  {fmt_size(done)} / {fmt_size(total)}")
                            # Même couche que la ligne précédente : mise à jour sur place
                            self.root.after(0, log_write, line, digest == last_digest)
                            last_digest = digest
                        else:
                            self.root.after(0, log_write, status, False)
                            last_digest = None

                    self.root.after(0, on_cancelled if cancel.is_set() else on_success)
                except Exception as e:
                    # Une coupure volontaire (shutdown du socket) lève une erreur : ce n'en est pas une
                    if cancel.is_set():
                        self.root.after(0, on_cancelled)
                    else:
                        self.root.after(0, on_failure, str(e))
                finally:
                    conn.close()

            def finish():
                """Remet l'état à zéro et réactive les boutons (thread principal)."""
                pull_state.update(active=False, model=None, cancel=None, sock=None)
                if dlg.winfo_exists():
                    refresh_list()

            def on_success():
                finish()
                log_write(t("log_installed", model=model_name))
                self.fetch_installed_models()  # rafraîchit la liste des modèles installés
                self.set_status("status_installed_ok", "green", model=model_name)
                if dlg.winfo_exists():
                    dlg.after(800, refresh_list)  # laisse fetch_installed_models finir

            def on_failure(err=""):
                finish()
                log_write(t("log_failed", model=model_name, err=err))
                self.set_status("status_download_error", "red", model=model_name)

            def on_cancelled():
                finish()
                log_write(t("log_cancelled", model=model_name))
                self.set_status("status_download_stopped", "orange", model=model_name)

            threading.Thread(target=worker, daemon=True).start()

        def stop_pull():
            """Bouton « ■ Stop » : coupe la connexion ; Ollama arrête le téléchargement."""
            cancel = pull_state["cancel"]
            if not pull_state["active"] or cancel is None or cancel.is_set():
                return
            cancel.set()
            sock = pull_state["sock"]
            if sock:
                try:
                    sock.shutdown(socket.SHUT_RDWR)  # débloque le thread de lecture
                except OSError:
                    pass  # connexion déjà fermée

        def close_dialog():
            """Ferme la fenêtre en arrêtant un éventuel téléchargement."""
            stop_pull()
            dlg.destroy()

        dlg.protocol("WM_DELETE_WINDOW", close_dialog)
        refresh_list()

    # ------------------------------------------------------------------
    # Configuration et modèles installés
    # ------------------------------------------------------------------
    def _load_config(self):
        """Mémorise le dernier modèle choisi ; il ne sera sélectionné que s'il est installé."""
        self._saved_model = self.root.settings.get("last_model", "")

    def _save_config(self):
        """Enregistre le modèle courant dans settings.json."""
        self._saved_model = self.current_model.get()
        self.root.settings["last_model"] = self._saved_model
        self.root.save_settings()

    def fetch_installed_models(self):
        """Interroge Ollama (/api/tags) : la liste ne contient que les modèles installés."""
        def worker():
            try:
                with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as resp:
                    data = json.loads(resp.read().decode())
                models = [m["name"] for m in data.get("models", [])]
                self.root.after(0, self._update_models_list, models)
            except Exception:
                self.root.after(0, self._models_unavailable)

        threading.Thread(target=worker, daemon=True).start()

    def _models_unavailable(self):
        """Ollama injoignable : aucun modèle n'est proposé (plus de nom « fantôme »)."""
        self.installed_models = []
        self.model_combo["values"] = []
        self.current_model.set("")
        self.set_status("status_ollama_error", "red")
        self.root.refresh_info()

    def _update_models_list(self, models):
        """Met à jour la liste déroulante : uniquement les modèles réellement installés."""
        self.installed_models = models
        self.model_combo["values"] = models

        if not models:
            self.current_model.set("")
            self.set_status("status_no_model", "red")
        else:
            # Modèle en cours, sinon dernier modèle mémorisé, à condition qu'il soit installé ;
            # à défaut, le premier de la liste
            current = self.current_model.get() or self._saved_model
            if current not in models:
                current = models[0]
            self.current_model.set(current)
            if current != self._saved_model:
                self._save_config()
            # On ne remplace que les messages d'erreur (pas « installé avec succès », etc.)
            if not self.generation and self._status[0] in ("status_ollama_error", "status_no_model"):
                self.set_status("status_ready")
        self.root.refresh_info()

    # ------------------------------------------------------------------
    # Changement de modèle : « ollama stop » sur l'ancien
    # ------------------------------------------------------------------
    def _unload_async(self, old_model):
        """Lance « ollama stop old_model » dans un thread (mémorisé pour pouvoir l'attendre)."""
        def worker():
            stop_model(old_model)
            self.root.after(0, self._after_unload, old_model)

        self.set_status("status_unloading", "orange", model=old_model)
        self._unload_thread = threading.Thread(target=worker, daemon=True)
        self._unload_thread.start()

    def _after_unload(self, old_model):
        """Fin du déchargement (thread principal)."""
        if not self.generation:
            self.set_status("status_unloaded", "green", model=old_model)
        self.root.refresh_info()

    def _on_model_selected(self, event=None):
        """Choix d'un autre modèle dans la liste : on libère la mémoire de l'ancien."""
        new_model = self.current_model.get()
        old_model = self.loaded_model
        self._save_config()
        if old_model and old_model != new_model:
            self.loaded_model = None
            self._unload_async(old_model)
        self.root.refresh_info()

    # ------------------------------------------------------------------
    # Envoi d'un message et streaming de la réponse
    # ------------------------------------------------------------------
    def send_message(self):
        """Envoie le prompt (et la pièce jointe éventuelle) au modèle sélectionné."""
        if self.generation:
            return  # la touche Entrée ne doit pas lancer une 2e réponse en parallèle

        prompt = self.entry_msg.get().strip()
        model = self.current_model.get()
        # Rien à envoyer (ni texte ni fichier) ou aucun modèle choisi : on sort
        if (not prompt and not self.attached_file_path) or not model:
            return

        attachment_name = os.path.basename(self.attached_file_path) if self.attached_file_path else None
        extra_text, images = self._read_attachment()
        full_prompt = prompt + extra_text  # le contenu du fichier est ajouté au prompt

        # Première question d'une nouvelle conversation : on crée le fichier de session
        if not self.current_session_id:
            self._create_session(prompt, attachment_name)

        # Garde-fou : si un autre modèle est encore chargé, on le décharge avant de continuer
        if self.loaded_model and self.loaded_model != model:
            self._unload_async(self.loaded_model)
        self.loaded_model = model

        # Affichage du message de l'utilisateur dans la zone de chat
        self.entry_msg.delete(0, tk.END)
        display_text = prompt + (f" [📎 {attachment_name}]" if attachment_name else "")
        self._append_text(f"\n{t('you')}:\n", "user")
        self._append_text(f"{display_text}\n", "assistant")

        # Message au format de l'API Ollama : {"role", "content", ["images"]}
        message = {"role": "user", "content": full_prompt}
        if images:
            message["images"] = images
        self.chat_history.append(message)

        self._clear_attachment()
        self.set_busy(True)  # bloque l'envoi pendant que le modèle répond

        # Options relevées au moment de l'envoi (réglages de l'onglet Configuration).
        # num_gpu = 0 : aucune couche sur le GPU, tout est calculé par le processeur.
        options = {
            "num_ctx": self.root.settings["num_ctx"],
            "temperature": self.root.settings["temperature"],
            "num_gpu": 0,
        }

        # Consigne de langue : un message « system » placé en tête de la requête.
        # Il est construit à chaque envoi avec la langue courante de l'interface et
        # n'est PAS ajouté à chat_history : les anciennes conversations suivent donc
        # automatiquement la langue choisie, et les fichiers de session restent propres.
        messages = [{"role": "system", "content": t("system_prompt")}] + list(self.chat_history)

        # En-tête de la réponse, puis génération dans un thread (streaming)
        self._append_text(f"\n{model}:\n", "user")
        self.current_assistant_reply = ""
        # Un dictionnaire par réponse : permet de l'interrompre et d'ignorer ensuite
        # les fragments qui arriveraient encore de son thread
        self.generation = {"stop": threading.Event(), "sock": None}
        threading.Thread(
            target=self._stream_worker,
            args=(model, messages, options, self.generation, self._unload_thread),
            daemon=True,
        ).start()

    def _create_session(self, prompt, attachment_name):
        """Crée un nouveau fichier de session nommé d'après la date et l'heure."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_session_id = f"chat_{timestamp}.json"

        # Titre = début du premier message (30 caractères max), sinon nom du fichier joint
        if prompt:
            title = prompt[:30] + "..." if len(prompt) > 30 else prompt
        else:
            title = attachment_name or t("conversation")

        self._save_session_file(self.current_session_id, title, [])
        self._load_sessions_list()

    def _stream_worker(self, model, messages, options, generation, unload_thread):
        """
        Thread de génération : attend la fin d'un éventuel « ollama stop », puis envoie
        la consigne de langue et tout l'historique à /api/chat et lit la réponse au fil
        de l'eau (une ligne JSON par fragment de texte). On utilise http.client pour
        garder la main sur la connexion réseau, que stop_generation() peut couper à
        tout moment.
        """
        # L'ancien modèle doit être déchargé AVANT de charger le nouveau (RAM limitée)
        if unload_thread is not None:
            unload_thread.join(timeout=40)

        payload = json.dumps(
            {"model": model, "messages": messages, "stream": True, "options": options}
        ).encode("utf-8")
        url = urllib.parse.urlsplit(OLLAMA_URL)
        conn = http.client.HTTPConnection(url.hostname, url.port)

        try:
            conn.connect()
            generation["sock"] = conn.sock
            if generation["stop"].is_set():
                return  # interrompu avant même l'envoi
            conn.request("POST", "/api/chat", body=payload,
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                detail = response.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {response.status} {response.reason} {detail}")
            # La réponse est lue ligne par ligne : chaque ligne est un objet JSON
            for line in response:
                if generation["stop"].is_set():
                    return
                if not line.strip():
                    continue
                chunk = json.loads(line.decode("utf-8"))
                content = chunk.get("message", {}).get("content", "")
                if content:
                    self.root.after(0, self._receive_chunk, generation, content)
            self.root.after(0, self._finalize_response, generation)
        except Exception as e:
            self.root.after(0, self._handle_error, generation, str(e))
        finally:
            conn.close()

    def _receive_chunk(self, generation, content):
        """Ajoute un fragment, sauf s'il vient d'une réponse interrompue."""
        if generation is not self.generation:
            return
        self.current_assistant_reply += content
        self._append_text(content, "assistant")

    def stop_generation(self):
        """Bouton « ■ » : coupe la connexion et conserve le texte déjà reçu."""
        generation = self.generation
        if not generation:
            return
        generation["stop"].set()
        if generation["sock"]:
            try:
                # shutdown() débloque le thread même si aucun texte n'est encore arrivé ;
                # Ollama voit la déconnexion et arrête de calculer
                generation["sock"].shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # connexion déjà fermée
        self._append_text(f"\n{t('interrupted')}\n", "system")
        if self.current_assistant_reply:
            self._finalize_response(generation)  # garde la réponse partielle
        else:
            self._abandon_request()              # rien reçu : on annule la question

    def _finalize_response(self, generation):
        """Fin de génération : mémorise la réponse, rétablit le bouton, sauvegarde."""
        if generation is not self.generation:
            return  # réponse déjà interrompue
        self.generation = None
        self.chat_history.append({"role": "assistant", "content": self.current_assistant_reply})
        self.set_busy(False)
        self.set_status("status_ready")
        self.save_current_session()
        self.root.refresh_info()  # le modèle est maintenant chargé : taille et contexte réels

    def _handle_error(self, generation, err_msg):
        """En cas d'erreur : affiche le message et annule le dernier envoi."""
        if generation is not self.generation:
            return  # erreur provoquée par l'interruption volontaire
        self._append_text(f"\n{t('ollama_error', err=err_msg)}\n", "system")
        self._abandon_request()

    def _abandon_request(self):
        """Retire la question restée sans réponse, pour garder un historique cohérent."""
        self.generation = None
        if self.chat_history and self.chat_history[-1]["role"] == "user":
            self.chat_history.pop()
        self.set_busy(False)

    def start_new_chat(self):
        """Bouton « + » : repart d'une conversation vide (le fichier sera créé à l'envoi)."""
        self.stop_generation()  # une réponse en cours reste dans son ancienne conversation
        self.current_session_id = None
        self.chat_history = []
        self._clear_attachment()
        self._clear_chat()
        self.lst_sessions.selection_clear(0, tk.END)

    def delete_current_chat(self):
        """Bouton « - » : supprime la conversation sélectionnée dans la liste."""
        selection = self.lst_sessions.curselection()
        if not selection or selection[0] >= len(self.sessions_files):
            return

        filename = self.sessions_files[selection[0]]
        try:
            filepath = os.path.join(DATA_DIR, filename)
            # Si c'était la conversation affichée, on vide l'écran (avant la suppression,
            # sinon l'arrêt d'une réponse en cours recréerait le fichier)
            if self.current_session_id == filename:
                self.start_new_chat()
            if os.path.exists(filepath):
                os.remove(filepath)
            self._load_sessions_list()
        except Exception:
            pass

    def save_current_session(self):
        """Sauvegarde l'historique de la conversation courante en conservant son titre."""
        if not self.current_session_id or not self.chat_history:
            return

        filepath = os.path.join(DATA_DIR, self.current_session_id)
        title = t("untitled")
        # On relit le titre déjà enregistré pour ne pas l'écraser
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    title = json.load(f).get("title", title)
            except Exception:
                pass

        self._save_session_file(self.current_session_id, title, self.chat_history)
        self._load_sessions_list()

    def _save_session_file(self, filename, title, history):
        """Écrit un fichier de session : {"title": ..., "history": [...]}."""
        with open(os.path.join(DATA_DIR, filename), "w", encoding="utf-8") as f:
            json.dump({"title": title, "history": history}, f, ensure_ascii=False, indent=2)

    def _load_sessions_list(self):
        """Remplit la liste de gauche avec les sessions (les plus récentes en premier)."""
        selected = self.current_session_id  # pour restaurer la sélection ensuite
        self.lst_sessions.delete(0, tk.END)
        self.sessions_files = []

        if not os.path.exists(DATA_DIR):
            return

        # Les noms contiennent la date : un tri inverse place les plus récents en haut
        for filename in sorted((f for f in os.listdir(DATA_DIR) if f.endswith(".json")), reverse=True):
            try:
                with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
                    title = json.load(f).get("title", t("untitled"))
            except Exception:
                continue  # fichier illisible : on l'ignore
            self.lst_sessions.insert(tk.END, f"  {title}")
            self.sessions_files.append(filename)  # même index que dans la Listbox

        # Remet en surbrillance la conversation en cours
        if selected in self.sessions_files:
            self.lst_sessions.selection_set(self.sessions_files.index(selected))

    def on_session_select(self, event):
        """Clic sur une conversation : charge son historique et le réaffiche."""
        selection = self.lst_sessions.curselection()
        if not selection or selection[0] >= len(self.sessions_files):
            return

        filename = self.sessions_files[selection[0]]
        if self.generation:
            if filename == self.current_session_id:
                return  # reclic sur la conversation en train de répondre
            self.stop_generation()
            # La sauvegarde a reconstruit la liste : on resélectionne le choix
            self.lst_sessions.selection_clear(0, tk.END)
            self.lst_sessions.selection_set(self.sessions_files.index(filename))
        self.current_session_id = filename

        try:
            with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
                self.chat_history = json.load(f).get("history", [])
        except Exception as e:
            messagebox.showerror(t("error_title"), t("cannot_load_chat", err=e))
            return

        # Réaffichage complet de la conversation
        self._render_history()


# ============================================================================
# ONGLET 2 : CONFIGURATION (installation, contexte, créativité, langue)
# ============================================================================
class ConfigTab(ttk.Frame):
    """Onglet de configuration : état, actions, réglages et console de journal."""

    OK_COLOR, WARN_COLOR, KO_COLOR = "#2ecc71", "#f39c12", "#e74c3c"

    # Largeur (en pixels) à laquelle les commentaires des trois cadres de réglages
    # passent à la ligne : la fenêtre minimale (1024 px) offre ~320 px par cadre.
    HINT_WRAP = 290

    def __init__(self, parent, root, on_install_done=None):
        super().__init__(parent)
        self.root = root
        # Fonction appelée après une installation réussie (ici : rafraîchir les modèles du Chat)
        self.on_install_done = on_install_done
        self.buttons = []  # pour pouvoir tous les (dés)activer d'un coup

        self._build_ui()

    def _build_ui(self):
        """Construit l'en-tête d'état, les 2 boutons, les 3 cadres de réglages et la console."""
        # --- En-tête : état d'Ollama ---
        header = ttk.Frame(self, style="Header.TFrame", padding=12)
        header.pack(fill=tk.X)
        lbl_state = ttk.Label(header, style="HeaderSub.TLabel")
        lbl_state.pack(anchor=tk.W)
        self.root.bind_text(lbl_state, "system_state")

        self.status_labels = {}
        for key in ("ollama", "usage"):
            row = ttk.Frame(header, style="Header.TFrame")
            row.pack(fill=tk.X, pady=1)
            lbl_key = ttk.Label(row, style="HeaderKey.TLabel", width=20)
            lbl_key.pack(side=tk.LEFT)
            self.root.bind_text(lbl_key, f"row_{key}")
            lbl = ttk.Label(row, text=t("analyzing"), style="HeaderStatus.TLabel")
            lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.status_labels[key] = lbl

        # --- Boutons d'action : (clé de traduction, méthode, style de couleur) ---
        # Placés dans une grille aux colonnes de poids égal et de groupe commun
        # (« uniform ») : les deux boutons ont toujours exactement la même largeur,
        # quelle que soit la longueur de leur texte, et le texte tient sur une ligne.
        actions = [
            ("btn_install", self.run_install_thread, "Install.TButton"),
            ("btn_check", self.run_status_thread, "Status.TButton"),
        ]
        btn_frame = ttk.Frame(self, padding=(10, 10))
        btn_frame.pack(fill=tk.X)
        for col, (key, command, style) in enumerate(actions):
            btn_frame.columnconfigure(col, weight=1, uniform="actions")
            btn = ttk.Button(btn_frame, command=command, style=style, cursor="hand2")
            self.root.bind_text(btn, key)
            btn.grid(row=0, column=col, padx=3, sticky="ew")
            self.buttons.append(btn)

        # --- Réglages : Contexte | Créativité | Langue ---
        opts = ttk.Frame(self)
        opts.pack(fill=tk.X, padx=20, pady=(0, 8))
        for col in range(3):
            opts.columnconfigure(col, weight=1, uniform="opt")

        # Cadre 1 : contexte
        ctx_box = ttk.LabelFrame(opts, padding=6)
        ctx_box.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.root.bind_text(ctx_box, "ctx_box")
        self.var_ctx = tk.IntVar(value=self.root.settings["num_ctx"])
        for value in CTX_VALUES:
            radio = ttk.Radiobutton(
                ctx_box, value=value, variable=self.var_ctx, command=self._on_ctx_change,
            )
            radio.pack(anchor=tk.W)
            self.root.bind_text(radio, lambda v=value: f"{v} {t('tokens')}")
            hint = ttk.Label(ctx_box, style="Hint.TLabel", wraplength=self.HINT_WRAP)
            hint.pack(anchor=tk.W, padx=(22, 0), pady=(0, 6))
            self.root.bind_text(hint, f"ctx_desc_{value}")

        # Cadre 2 : créativité
        temp_box = ttk.LabelFrame(opts, padding=6)
        temp_box.grid(row=0, column=1, sticky="nsew", padx=5)
        self.root.bind_text(temp_box, "temp_box")
        # StringVar : évite les ambiguïtés d'affichage des flottants ("1" / "1.0")
        self.var_temp = tk.StringVar(value=f"{self.root.settings['temperature']:.1f}")
        for value in TEMP_VALUES:
            radio = ttk.Radiobutton(
                temp_box, value=f"{value:.1f}", variable=self.var_temp, command=self._on_temp_change,
            )
            radio.pack(anchor=tk.W)
            self.root.bind_text(radio, lambda v=value: f"{v:.1f} — {t(f'temp_name_{v:.1f}')}")
            hint = ttk.Label(temp_box, style="Hint.TLabel", wraplength=self.HINT_WRAP)
            hint.pack(anchor=tk.W, padx=(22, 0), pady=(0, 4))
            self.root.bind_text(hint, f"temp_desc_{value:.1f}")

        # Cadre 3 : langue (les noms des langues ne sont pas traduits : chacun s'écrit
        # dans sa propre langue, pour qu'on le reconnaisse même si l'interface est
        # dans une langue incomprise)
        lang_box = ttk.LabelFrame(opts, padding=6)
        lang_box.grid(row=0, column=2, sticky="nsew", padx=(5, 0))
        self.root.bind_text(lang_box, "lang_box")
        self.var_lang = tk.StringVar(value=self.root.settings["language"])
        for code, name in LANGUAGES.items():
            ttk.Radiobutton(
                lang_box, text=name, value=code, variable=self.var_lang,
                command=self._on_lang_change,
            ).pack(anchor=tk.W, pady=1)
        hint = ttk.Label(lang_box, style="Hint.TLabel", wraplength=self.HINT_WRAP)
        hint.pack(anchor=tk.W, padx=(22, 0), pady=(4, 0))
        self.root.bind_text(hint, "lang_hint")

        # --- Console façon terminal : fond noir, texte vert, lecture seule ---
        lbl_log = ttk.Label(self, style="Bold.TLabel")
        lbl_log.pack(anchor=tk.W, padx=20)
        self.root.bind_text(lbl_log, "log_label")
        log_frame = ttk.Frame(self)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(5, 12))

        log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL)
        self.log_area = tk.Text(
            log_frame, height=6, bg="#1e1e1e", fg="#00ff00", font=("Monospace", 10),
            state=tk.DISABLED, yscrollcommand=log_scroll.set,
        )
        log_scroll.config(command=self.log_area.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.log(t("log_ready") + "\n")
        self.log("-" * 65 + "\n")

        # Premier relevé des états, puis à chaque fois que l'onglet redevient visible (<Map>)
        self.refresh_status()
        self.bind("<Map>", lambda e: self.refresh_status())

    # ------------------------------------------------------------------
    # Réglages : contexte, créativité et langue
    # ------------------------------------------------------------------
    def _on_ctx_change(self):
        """Mémorise la taille du contexte (appliquée à partir du prochain message)."""
        self.root.settings["num_ctx"] = self.var_ctx.get()
        self.root.save_settings()
        self.root.refresh_info()
        self.log(t("log_setting_ctx", value=self.var_ctx.get()) + "\n")

    def _on_temp_change(self):
        """Mémorise la créativité (appliquée à partir du prochain message)."""
        self.root.settings["temperature"] = float(self.var_temp.get())
        self.root.save_settings()
        self.root.refresh_info()
        self.log(t("log_setting_temp", value=self.var_temp.get()) + "\n")

    def _on_lang_change(self):
        """
        Change la langue de l'interface (immédiat) et des réponses du Chat
        (à partir du prochain message).
        """
        code = self.var_lang.get()
        set_language(code)
        self.root.settings["language"] = code
        self.root.save_settings()
        self.root.retranslate()  # met à jour tous les textes de l'interface
        self.log(t("log_setting_lang", value=LANGUAGES[code]) + "\n")

    def on_language_changed(self):
        """Appelé par la fenêtre principale après un changement de langue."""
        self.refresh_status()  # les états de l'en-tête sont recalculés dans la nouvelle langue

    # ------------------------------------------------------------------
    # États affichés dans l'en-tête
    # ------------------------------------------------------------------
    def refresh_status(self):
        """Relit tous les états dans un thread, puis met l'en-tête à jour."""
        def worker():
            try:
                states = self._collect_status()
            except Exception as e:
                states = {"ollama": (t("st_analysis_error", err=e), self.KO_COLOR)}
            self.root.after(0, self._apply_status, states)

        threading.Thread(target=worker, daemon=True).start()

    def _apply_status(self, states):
        """Applique les (texte, couleur) calculés aux étiquettes (thread principal)."""
        for key, (text, color) in states.items():
            if key in self.status_labels:
                self.status_labels[key].config(text=text, foreground=color)

    @staticmethod
    def _run(cmd):
        """Exécute une commande et renvoie sa sortie (chaîne vide en cas d'échec)."""
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return ""

    def _collect_status(self):
        """Calcule l'état de chaque ligne : {clé: (texte, couleur)}. Thread secondaire."""
        ok, warn, ko, grey = self.OK_COLOR, self.WARN_COLOR, self.KO_COLOR, "#95a5a6"
        states = {}

        # --- Ollama : binaire présent + service actif ---
        if shutil.which("ollama"):
            service = self._run(["systemctl", "is-active", "ollama"]).strip()
            if service == "active":
                states["ollama"] = (t("st_installed_active"), ok)
            else:
                states["ollama"] = (t("st_installed_service", state=service or t("st_service_missing")), warn)
        else:
            states["ollama"] = (t("st_not_installed"), ko)

        # --- Utilisation réelle : /api/ps liste les modèles chargés en mémoire.
        # size = taille totale, size_vram = part placée sur le GPU (0 = processeur seul).
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/ps", timeout=3) as resp:
                loaded = json.loads(resp.read().decode()).get("models", [])
            if not loaded:
                states["usage"] = (t("st_no_model_loaded"), grey)
            else:
                parts = []
                for m in loaded:
                    where = t("st_cpu_only") if m.get("size_vram", 0) == 0 else t("st_gpu_partial")
                    parts.append(t("st_model_ram", name=m.get("name", "?"),
                                   size=fmt_size(m.get("size", 0)), where=where))
                any_gpu = any(m.get("size_vram", 0) > 0 for m in loaded)
                states["usage"] = ("⚠ " if any_gpu else "✔ ") + " ; ".join(parts), (warn if any_gpu else ok)
        except Exception:
            states["usage"] = (t("st_unreachable"), ko)
        return states

    # ------------------------------------------------------------------
    # Journal et exécution en arrière-plan
    # ------------------------------------------------------------------
    def log(self, message):
        """Écrit dans la console. Utilisable depuis n'importe quel thread."""
        self.root.after(0, self._append_log, message)

    def _append_log(self, message):
        """Écriture effective dans la console (thread principal uniquement)."""
        self.log_area.config(state=tk.NORMAL)
        self.log_area.insert(tk.END, message)
        self.log_area.see(tk.END)
        self.log_area.config(state=tk.DISABLED)

    def _set_buttons(self, enabled):
        """Active ou désactive les boutons (évite de lancer deux actions en parallèle)."""
        state = tk.NORMAL if enabled else tk.DISABLED
        self.root.after(0, lambda: [b.config(state=state) for b in self.buttons])

    def _run_in_thread(self, func):
        """
        Exécute `func` dans un thread : les boutons sont bloqués pendant l'action,
        toute exception est affichée dans le journal, et les boutons sont
        toujours réactivés à la fin (bloc finally).
        """
        def wrapper():
            self._set_buttons(False)
            try:
                func()
            except Exception as e:
                self.log("\n" + t("log_exception", err=e) + "\n")
            finally:
                self._set_buttons(True)
                self.refresh_status()  # met l'en-tête à jour après chaque action

        threading.Thread(target=wrapper, daemon=True).start()

    def run_install_thread(self):
        self._run_in_thread(self.install_ollama)

    def run_status_thread(self):
        self._run_in_thread(self.check_status)

    def install_ollama(self):
        """Installe ou met à jour Ollama avec le script officiel (relancé = mise à jour)."""
        self.log("\n" + t("log_install_start") + "\n")
        # pkexec : demande les droits administrateur via une fenêtre graphique (polkit).
        # Sans cela, le script appellerait « sudo », impossible sans terminal interactif.
        cmd = "curl -fsSL https://ollama.com/install.sh | pkexec env sh"
        process = subprocess.Popen(
            ["bash", "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # fusionne les erreurs avec la sortie normale
            text=True,
            bufsize=1,                 # lecture ligne par ligne, pour un affichage en direct
        )
        for line in process.stdout:
            self.log(line)
        process.wait()

        if process.returncode == 0:
            self.log("\n" + t("log_install_ok") + "\n")
            if self.on_install_done:
                # Délai de 3 s : laisse au service le temps de démarrer
                self.root.after(3000, self.on_install_done)
        else:
            self.log("\n" + t("log_install_err", code=process.returncode) + "\n")
            self._log_pkexec_hint(process.returncode)

    def _log_pkexec_hint(self, returncode):
        """Explique les codes de retour typiques de pkexec (126 : fenêtre fermée, 127 : refusé)."""
        if returncode in (126, 127):
            self.log(t("log_pkexec_hint") + "\n")

    def check_status(self):
        """Affiche l'état du service systemd « ollama » dans le journal."""
        self.log("\n" + t("log_check_start") + "\n")

        # 'is-active' renvoie un mot simple : active, inactive, failed...
        active = subprocess.run(["systemctl", "is-active", "ollama"], capture_output=True, text=True)
        self.log(t("log_engine_state", state=active.stdout.strip().upper()) + "\n")

        # 'status' donne le détail complet (PID, dernières lignes de log...)
        full = subprocess.run(
            ["systemctl", "status", "ollama", "--no-pager"], capture_output=True, text=True
        )
        self.log((full.stdout + "\n") if full.stdout else t("log_service_missing") + "\n")


# ============================================================================
# FENÊTRE PRINCIPALE
# ============================================================================
class OllamaMini(tk.Tk):
    """Fenêtre principale : un ttk.Notebook contenant les deux onglets."""

    def __init__(self):
        super().__init__()
        self.title("Ollama Mini")
        self.geometry("1024x650")    # taille initiale
        self.minsize(1024, 650)      # taille minimale (empêche de réduire la fenêtre)

        # Réglages partagés par les deux onglets (chargés AVANT de créer les onglets)
        self.settings = load_settings()
        set_language(self.settings["language"])  # langue active dès la construction de l'interface
        self._info_busy = False   # un relevé « ollama ps » est en cours
        self._info_dirty = False  # une actualisation a été demandée pendant ce relevé

        # Registre des textes traduisibles : liste de (widget, option, fonction_de_texte).
        # Voir bind_text() et retranslate().
        self._i18n = []

        self._load_icon()
        self._configure_styles()     # les styles doivent exister avant de créer les widgets

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.chat_tab = ChatTab(self.notebook, self)
        # Après l'installation d'Ollama, on demande à l'onglet Chat de relire les modèles
        self.config_tab = ConfigTab(
            self.notebook, self, on_install_done=self.chat_tab.fetch_installed_models
        )

        self.notebook.add(self.chat_tab, text=t("tab_chat"))
        self.notebook.add(self.config_tab, text=t("tab_config"))

        # Version tout à droite de la barre d'onglets, et à sa gauche : taille du modèle,
        # contexte et créativité. place() superpose les étiquettes au Notebook (créées
        # après lui, elles restent au-dessus), ancrées en haut à droite.
        self.lbl_version = ttk.Label(self, text=f"v{APP_VERSION}", foreground="#666666")
        self.lbl_version.place(relx=1.0, x=-10, y=4, anchor="ne")
        self.lbl_info = ttk.Label(self, text="", foreground="#333333")
        self.lbl_info.place(relx=1.0, x=-58, y=4, anchor="ne")
        self._info_tick()

        # Lecture de la liste des modèles installés au démarrage
        self.after(200, self.chat_tab.fetch_installed_models)

    # ------------------------------------------------------------------
    # Traduction de l'interface
    # ------------------------------------------------------------------
    def bind_text(self, widget, source, option="text"):
        """
        Affiche un texte traduit dans `widget` et le mémorise pour le retraduire
        quand la langue change.
          - source : clé de traduction (str), ou fonction sans argument qui
                     renvoie le texte (pour les textes composés).
          - option : option du widget à renseigner (« text » par défaut).
        """
        func = source if callable(source) else (lambda: t(source))
        self._i18n.append((widget, option, func))
        widget.config(**{option: func()})

    def retranslate(self):
        """Met à jour tous les textes de l'interface dans la langue courante."""
        alive = []
        for widget, option, func in self._i18n:
            try:
                widget.config(**{option: func()})
                alive.append((widget, option, func))
            except tk.TclError:
                pass  # widget détruit : on l'oublie
        self._i18n = alive

        self.notebook.tab(self.chat_tab, text=t("tab_chat"))
        self.notebook.tab(self.config_tab, text=t("tab_config"))
        self.chat_tab.on_language_changed()
        self.config_tab.on_language_changed()
        self.refresh_info()

    # ------------------------------------------------------------------
    # Réglages et affichage d'informations
    # ------------------------------------------------------------------
    def save_settings(self):
        """Enregistre les réglages dans settings.json."""
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # non bloquant

    def _info_tick(self):
        """Actualise l'affichage toutes les 5 s (le modèle est déchargé par Ollama après 5 min)."""
        self.refresh_info()
        self.after(5000, self._info_tick)

    def refresh_info(self):
        """
        Met à jour « Taille | Contexte | Créativité » à gauche de la version.
        Taille et contexte viennent de « ollama ps » (modèle réellement chargé) ;
        « — » s'affiche tant que le modèle sélectionné n'est pas chargé en mémoire.
        La créativité est le réglage choisi dans l'onglet Configuration.
        """
        if not hasattr(self, "lbl_info"):
            return  # appelé avant la création de l'étiquette
        if self._info_busy:
            self._info_dirty = True  # on refera un relevé dès que le courant sera fini
            return
        self._info_busy = True

        def worker():
            try:
                loaded = ps_info()
            except Exception:
                loaded = []
            try:
                self.after(0, self._apply_info, loaded)
            except Exception:
                pass  # fenêtre déjà fermée

        threading.Thread(target=worker, daemon=True).start()

    def _apply_info(self, loaded):
        """Affiche le relevé (thread principal)."""
        self._info_busy = False
        model = self.chat_tab.current_model.get()
        entry = next((m for m in loaded if m["name"] == model), None)
        size = (entry or {}).get("size") or "—"
        ctx = (entry or {}).get("context") or "—"
        self.lbl_info.config(
            text=t("info_line", size=size, ctx=ctx, temp=f"{self.settings['temperature']:.1f}")
        )
        if self._info_dirty:
            self._info_dirty = False
            self.refresh_info()

    def _load_icon(self):
        """Charge l'icône de la fenêtre si le fichier PNG est présent."""
        if not os.path.exists(ICON_PATH):
            return
        try:
            # On garde une référence (self._icon) sinon Python supprime l'image
            self._icon = tk.PhotoImage(file=ICON_PATH)
            self.iconphoto(True, self._icon)
        except Exception as e:
            print(f"Impossible de charger l'icône : {e}")

    def _configure_styles(self):
        """Définit les styles ttk (polices, couleurs des boutons et de l'en-tête)."""
        style = ttk.Style(self)
        # Le thème « clam » respecte mieux les couleurs personnalisées que le thème par défaut
        if "clam" in style.theme_names():
            style.theme_use("clam")

        # Styles des étiquettes
        style.configure("Title.TLabel", font=("sans-serif", 10, "bold"))
        style.configure("Bold.TLabel", font=("sans-serif", 9, "bold"))
        style.configure("Status.TLabel", font=("sans-serif", 9, "italic"))
        style.configure("Attach.TLabel", font=("sans-serif", 8, "italic"))
        style.configure("Hint.TLabel", font=("sans-serif", 9), foreground="#555555")
        style.configure("Send.TButton", font=("sans-serif", 11, "bold"), padding=2)

        # Styles de l'en-tête de l'onglet Configuration
        style.configure("Header.TFrame", background="#2c3e50")
        style.configure("HeaderSub.TLabel", background="#2c3e50", foreground="#bdc3c7",
                        font=("Helvetica", 10))
        style.configure("HeaderKey.TLabel", background="#2c3e50", foreground="white",
                        font=("Helvetica", 10, "bold"))
        style.configure("HeaderStatus.TLabel", background="#2c3e50", foreground="#bdc3c7",
                        font=("Helvetica", 10))

        # Boutons colorés : nom du style -> (couleur normale, couleur au survol)
        colors = {
            "Install.TButton": ("#27ae60", "#2ecc71"),
            "Status.TButton": ("#8e44ad", "#9b59b6"),
        }
        for name, (normal, hover) in colors.items():
            style.configure(name, background=normal, foreground="white",
                            font=("Helvetica", 11, "bold"), padding=8, anchor="center")
            # style.map : couleurs selon l'état du bouton (grisé, survolé)
            style.map(name,
                      background=[("disabled", "#95a5a6"), ("active", hover)],
                      foreground=[("disabled", "#ecf0f1")])


# Point d'entrée : exécuté uniquement si le fichier est lancé directement
# (et non importé comme module).
if __name__ == "__main__":
    OllamaMini().mainloop()  # mainloop() démarre la boucle d'événements Tkinter
