"""
Traductions de l'interface d'Ollama Mini (Français, Español, English).

Ce fichier doit se trouver dans le même dossier que ollama-mini-0.20.py.

Utilisation :
    from ollama_mini_i18n import t, set_language
    set_language("es")
    t("btn_check")                       # -> "Verificar el servicio"
    t("status_unloaded", model="gemma")  # les {champs} sont remplacés

Pour ajouter une langue : ajouter son code dans LANGUAGES et recopier un bloc
de TRANSLATIONS (toutes les clés du bloc « fr » doivent exister). Une clé
manquante retombe sur le français, puis sur le nom de la clé.
"""

# Langues proposées dans l'onglet Configuration : code -> nom (dans sa propre langue)
LANGUAGES = {"fr": "Français", "es": "Español", "en": "English"}
DEFAULT_LANGUAGE = "fr"

_current = DEFAULT_LANGUAGE


def set_language(code):
    """Choisit la langue active (ignorée si le code est inconnu)."""
    global _current
    if code in TRANSLATIONS:
        _current = code


def get_language():
    """Renvoie le code de la langue active."""
    return _current


def t(key, **kwargs):
    """Texte traduit dans la langue active ; les {champs} sont remplacés par kwargs."""
    text = TRANSLATIONS.get(_current, {}).get(key)
    if text is None:
        text = TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key)
    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text
    return text


TRANSLATIONS = {
    # ======================================================================
    # FRANÇAIS
    # ======================================================================
    "fr": {
        # --- Général ---
        "tab_chat": "  💬 Chat  ",
        "tab_config": "  ⚙ Configuration  ",
        "unit_gb": "Go",
        "unit_mb": "Mo",
        "decimal_sep": ",",
        "info_line": "Taille : {size}   |   Contexte : {ctx}   |   Créativité : {temp}",
        "error_title": "Erreur",

        # Consigne envoyée au modèle pour qu'il réponde dans la langue de l'interface
        "system_prompt": "Tu es un assistant serviable. Réponds toujours en français, même si la question "
                         "est posée dans une autre langue ou si un document joint est rédigé dans une autre langue.",

        # --- Onglet Chat ---
        "conversations": "Conversations",
        "model_label": "Modèle :",
        "manage_models": "Gestion des modèles",
        "you": "Vous",
        "assistant": "Assistant",
        "untitled": "Sans titre",
        "conversation": "Conversation",
        "interrupted": "[Réponse interrompue]",
        "ollama_error": "[Erreur Ollama: {err}]",
        "cannot_load_chat": "Impossible de charger la conversation : {err}",

        "status_ready": "Prêt",
        "status_ollama_error": "Erreur connexion Ollama",
        "status_no_model": "Aucun modèle installé : utilisez « Gestion des modèles »",
        "status_downloading": "Téléchargement de {model} en cours...",
        "status_installed_ok": "Modèle {model} installé avec succès !",
        "status_download_error": "Erreur lors du téléchargement de {model}",
        "status_download_stopped": "Téléchargement de {model} interrompu",
        "status_unloading": "Déchargement de {model}...",
        "status_unloaded": "{model} déchargé",

        # --- Pièces jointes ---
        "attached": "Fichier joint : {name}",
        "select_file": "Sélectionner un fichier",
        "ft_all": "Tous les fichiers supportés",
        "ft_text": "Fichiers texte",
        "ft_images": "Images",
        "ft_pdf": "Documents PDF",
        "file_content": "Contenu de {name}",
        "pdf_content": "Contenu PDF ({name})",
        "pdf_no_pypdf": "[Fichier PDF attaché : {name} (pypdf non installé)]",
        "cannot_read": "Impossible de lire « {name} » : {err}",

        # --- Gestionnaire de modèles ---
        "dlg_title": "Gestionnaire de modèles Ollama",
        "dlg_header": "Modèles légers (1 à 2 milliards de paramètres) pour PC sans carte graphique",
        "dlg_subheader": "Ils s'exécutent sur le processeur : comptez 1 à 2 Go de disque et de mémoire vive par modèle.",
        "close": "Fermer",
        "install_log": "Journal d'installation",
        "installed_tag": "[ Installé ]",
        "not_installed_tag": "[ Non installé ]",
        "download": "Télécharger",
        "stop": "■ Stop",
        "log_installed": "✔ {model} installé.",
        "log_failed": "✘ Échec du téléchargement de {model} : {err}",
        "log_cancelled": "■ Téléchargement de {model} interrompu.",
        "model_desc_llama3.2:1b": "Plus petit modèle de Meta (≈ 1,3 Go) : très rapide, idéal pour les questions simples, "
                                  "les résumés courts et les reformulations.",
        "model_desc_qwen2.5:1.5b": "Modèle généraliste d'Alibaba (≈ 1 Go) : bon en français et en rédaction, "
                                   "très économe en mémoire.",
        "model_desc_qwen2.5-coder:1.5b": "Version spécialisée en programmation (≈ 1 Go) : génère, explique et corrige "
                                         "du code (Python, JavaScript, etc.).",
        "model_desc_deepseek-r1:1.5b": "Modèle de raisonnement (≈ 1,1 Go) : « réfléchit » avant de répondre. "
                                       "Plus lent, mais utile pour la logique et les problèmes de maths.",
        "model_desc_moondream:1.8b": "Modèle visuel minuscule (≈ 1,7 Go) : décrit une image et répond à des questions "
                                     "simples sur une photo (joindre l'image avec le trombone).",
        "model_desc_gemma2:2b": "Modèle de Google (≈ 1,6 Go) : rédaction claire et explications soignées, "
                                "le plus qualitatif de cette liste pour du texte.",

        # --- Onglet Configuration ---
        "system_state": "État du système",
        "row_ollama": "Ollama",
        "row_usage": "Ollama utilise",
        "analyzing": "Analyse en cours...",
        "btn_install": "Installer ou mettre à jour Ollama",
        "btn_check": "Vérifier le service",
        "ctx_box": "Contexte (mémoire de la conversation)",
        "temp_box": "Créativité (température)",
        "lang_box": "Langue",
        "lang_hint": "Langue de l'interface. Le Chat répondra aussi dans cette langue.",
        "tokens": "tokens",
        "ctx_desc_2048": "Rapide et économe en mémoire vive. Recommandé pour un PC modeste : "
                         "conversations courtes à moyennes.",
        "ctx_desc_4096": "Mémoire de conversation doublée (longs échanges, documents joints), "
                         "mais davantage de RAM utilisée et des réponses plus lentes.",
        "temp_name_0.5": "Précise",
        "temp_name_0.7": "Équilibrée",
        "temp_name_1.0": "Créative",
        "temp_desc_0.5": "Réponses sobres et stables : idéal pour les faits, le code et les résumés.",
        "temp_desc_0.7": "Bon compromis entre fiabilité et variété : le réglage le plus courant.",
        "temp_desc_1.0": "Réponses plus variées et imaginatives (idées, histoires), "
                         "mais davantage de risques d'erreurs.",
        "log_label": "Journal d'exécution :",
        "log_ready": "Prêt.",
        "log_setting_ctx": "[RÉGLAGE] Contexte : {value} tokens.",
        "log_setting_temp": "[RÉGLAGE] Créativité : température {value}.",
        "log_setting_lang": "[RÉGLAGE] Langue : {value}.",

        "st_analysis_error": "Erreur d'analyse : {err}",
        "st_installed_active": "✔ Installé — service actif",
        "st_installed_service": "⚠ Installé — service {state}",
        "st_service_missing": "introuvable",
        "st_not_installed": "✘ Non installé",
        "st_no_model_loaded": "— Aucun modèle chargé (posez une question dans l'onglet Chat)",
        "st_cpu_only": "processeur seul",
        "st_gpu_partial": "GPU partiel",
        "st_model_ram": "{name} : {size} en RAM ({where})",
        "st_unreachable": "✘ Serveur Ollama injoignable",

        "log_exception": "[EXCEPTION] {err}",
        "log_install_start": ">>> Installation / mise à jour d'Ollama...",
        "log_install_ok": "[SUCCÈS] Ollama est installé et à jour !",
        "log_install_err": "[ERREUR] Fin avec le code {code}.",
        "log_pkexec_hint": "[AIDE] L'authentification administrateur a échoué ou a été annulée.\n"
                           "       Saisissez le mot de passe dans la fenêtre polkit, ou vérifiez qu'un agent\n"
                           "       polkit tourne (ex. lxpolkit, polkit-gnome) et que votre compte est administrateur.",
        "log_check_start": ">>> Vérification du service système...",
        "log_engine_state": "• État du moteur : {state}",
        "log_service_missing": "Service 'ollama' introuvable.",
    },

    # ======================================================================
    # ESPAÑOL
    # ======================================================================
    "es": {
        # --- General ---
        "tab_chat": "  💬 Chat  ",
        "tab_config": "  ⚙ Configuración  ",
        "unit_gb": "GB",
        "unit_mb": "MB",
        "decimal_sep": ",",
        "info_line": "Tamaño: {size}   |   Contexto: {ctx}   |   Creatividad: {temp}",
        "error_title": "Error",

        "system_prompt": "Eres un asistente servicial. Responde siempre en español, aunque la pregunta "
                         "esté formulada en otro idioma o el documento adjunto esté redactado en otro idioma.",

        # --- Pestaña Chat ---
        "conversations": "Conversaciones",
        "model_label": "Modelo:",
        "manage_models": "Gestión de modelos",
        "you": "Tú",
        "assistant": "Asistente",
        "untitled": "Sin título",
        "conversation": "Conversación",
        "interrupted": "[Respuesta interrumpida]",
        "ollama_error": "[Error de Ollama: {err}]",
        "cannot_load_chat": "No se puede cargar la conversación: {err}",

        "status_ready": "Listo",
        "status_ollama_error": "Error de conexión con Ollama",
        "status_no_model": "Ningún modelo instalado: use «Gestión de modelos»",
        "status_downloading": "Descargando {model}...",
        "status_installed_ok": "¡Modelo {model} instalado correctamente!",
        "status_download_error": "Error al descargar {model}",
        "status_download_stopped": "Descarga de {model} interrumpida",
        "status_unloading": "Descargando {model} de la memoria...",
        "status_unloaded": "{model} descargado de la memoria",

        # --- Archivos adjuntos ---
        "attached": "Archivo adjunto: {name}",
        "select_file": "Seleccionar un archivo",
        "ft_all": "Todos los archivos compatibles",
        "ft_text": "Archivos de texto",
        "ft_images": "Imágenes",
        "ft_pdf": "Documentos PDF",
        "file_content": "Contenido de {name}",
        "pdf_content": "Contenido PDF ({name})",
        "pdf_no_pypdf": "[Archivo PDF adjunto: {name} (pypdf no instalado)]",
        "cannot_read": "No se puede leer «{name}»: {err}",

        # --- Gestor de modelos ---
        "dlg_title": "Gestor de modelos de Ollama",
        "dlg_header": "Modelos ligeros (1 a 2 mil millones de parámetros) para PC sin tarjeta gráfica",
        "dlg_subheader": "Se ejecutan en el procesador: cuente con 1 a 2 GB de disco y de memoria RAM por modelo.",
        "close": "Cerrar",
        "install_log": "Registro de instalación",
        "installed_tag": "[ Instalado ]",
        "not_installed_tag": "[ No instalado ]",
        "download": "Descargar",
        "stop": "■ Detener",
        "log_installed": "✔ {model} instalado.",
        "log_failed": "✘ Error al descargar {model}: {err}",
        "log_cancelled": "■ Descarga de {model} interrumpida.",
        "model_desc_llama3.2:1b": "El modelo más pequeño de Meta (≈ 1,3 GB): muy rápido, ideal para preguntas sencillas, "
                                  "resúmenes cortos y reformulaciones.",
        "model_desc_qwen2.5:1.5b": "Modelo generalista de Alibaba (≈ 1 GB): bueno en francés y en redacción, "
                                   "muy económico en memoria.",
        "model_desc_qwen2.5-coder:1.5b": "Versión especializada en programación (≈ 1 GB): genera, explica y corrige "
                                         "código (Python, JavaScript, etc.).",
        "model_desc_deepseek-r1:1.5b": "Modelo de razonamiento (≈ 1,1 GB): «reflexiona» antes de responder. "
                                       "Más lento, pero útil para lógica y problemas de matemáticas.",
        "model_desc_moondream:1.8b": "Modelo visual diminuto (≈ 1,7 GB): describe una imagen y responde preguntas "
                                     "sencillas sobre una foto (adjunte la imagen con el clip).",
        "model_desc_gemma2:2b": "Modelo de Google (≈ 1,6 GB): redacción clara y explicaciones cuidadas, "
                                "el de más calidad de esta lista para texto.",

        # --- Pestaña Configuración ---
        "system_state": "Estado del sistema",
        "row_ollama": "Ollama",
        "row_usage": "Ollama utiliza",
        "analyzing": "Analizando...",
        "btn_install": "Instalar o actualizar Ollama",
        "btn_check": "Verificar el servicio",
        "ctx_box": "Contexto (memoria de la conversación)",
        "temp_box": "Creatividad (temperatura)",
        "lang_box": "Idioma",
        "lang_hint": "Idioma de la interfaz. El Chat también responderá en este idioma.",
        "tokens": "tokens",
        "ctx_desc_2048": "Rápido y económico en memoria RAM. Recomendado para un PC modesto: "
                         "conversaciones de cortas a medias.",
        "ctx_desc_4096": "Memoria de conversación duplicada (intercambios largos, documentos adjuntos), "
                         "pero usa más RAM y las respuestas son más lentas.",
        "temp_name_0.5": "Precisa",
        "temp_name_0.7": "Equilibrada",
        "temp_name_1.0": "Creativa",
        "temp_desc_0.5": "Respuestas sobrias y estables: ideal para hechos, código y resúmenes.",
        "temp_desc_0.7": "Buen equilibrio entre fiabilidad y variedad: el ajuste más habitual.",
        "temp_desc_1.0": "Respuestas más variadas e imaginativas (ideas, historias), "
                         "pero con más riesgo de errores.",
        "log_label": "Registro de ejecución:",
        "log_ready": "Listo.",
        "log_setting_ctx": "[AJUSTE] Contexto: {value} tokens.",
        "log_setting_temp": "[AJUSTE] Creatividad: temperatura {value}.",
        "log_setting_lang": "[AJUSTE] Idioma: {value}.",

        "st_analysis_error": "Error de análisis: {err}",
        "st_installed_active": "✔ Instalado — servicio activo",
        "st_installed_service": "⚠ Instalado — servicio {state}",
        "st_service_missing": "no encontrado",
        "st_not_installed": "✘ No instalado",
        "st_no_model_loaded": "— Ningún modelo cargado (haga una pregunta en la pestaña Chat)",
        "st_cpu_only": "solo procesador",
        "st_gpu_partial": "GPU parcial",
        "st_model_ram": "{name}: {size} en RAM ({where})",
        "st_unreachable": "✘ Servidor de Ollama inaccesible",

        "log_exception": "[EXCEPCIÓN] {err}",
        "log_install_start": ">>> Instalación / actualización de Ollama...",
        "log_install_ok": "[ÉXITO] ¡Ollama está instalado y actualizado!",
        "log_install_err": "[ERROR] Finalizó con el código {code}.",
        "log_pkexec_hint": "[AYUDA] La autenticación de administrador ha fallado o se ha cancelado.\n"
                           "        Introduzca la contraseña en la ventana de polkit, o compruebe que hay un agente\n"
                           "        polkit en ejecución (p. ej. lxpolkit, polkit-gnome) y que su cuenta es administradora.",
        "log_check_start": ">>> Verificación del servicio del sistema...",
        "log_engine_state": "• Estado del motor: {state}",
        "log_service_missing": "Servicio 'ollama' no encontrado.",
    },

    # ======================================================================
    # ENGLISH
    # ======================================================================
    "en": {
        # --- General ---
        "tab_chat": "  💬 Chat  ",
        "tab_config": "  ⚙ Settings  ",
        "unit_gb": "GB",
        "unit_mb": "MB",
        "decimal_sep": ".",
        "info_line": "Size: {size}   |   Context: {ctx}   |   Creativity: {temp}",
        "error_title": "Error",

        "system_prompt": "You are a helpful assistant. Always answer in English, even if the question "
                         "is asked in another language or an attached document is written in another language.",

        # --- Chat tab ---
        "conversations": "Conversations",
        "model_label": "Model:",
        "manage_models": "Manage models",
        "you": "You",
        "assistant": "Assistant",
        "untitled": "Untitled",
        "conversation": "Conversation",
        "interrupted": "[Response interrupted]",
        "ollama_error": "[Ollama error: {err}]",
        "cannot_load_chat": "Unable to load the conversation: {err}",

        "status_ready": "Ready",
        "status_ollama_error": "Ollama connection error",
        "status_no_model": "No model installed: use “Manage models”",
        "status_downloading": "Downloading {model}...",
        "status_installed_ok": "Model {model} installed successfully!",
        "status_download_error": "Error while downloading {model}",
        "status_download_stopped": "Download of {model} stopped",
        "status_unloading": "Unloading {model}...",
        "status_unloaded": "{model} unloaded",

        # --- Attachments ---
        "attached": "Attached file: {name}",
        "select_file": "Select a file",
        "ft_all": "All supported files",
        "ft_text": "Text files",
        "ft_images": "Images",
        "ft_pdf": "PDF documents",
        "file_content": "Content of {name}",
        "pdf_content": "PDF content ({name})",
        "pdf_no_pypdf": "[PDF file attached: {name} (pypdf not installed)]",
        "cannot_read": "Unable to read “{name}”: {err}",

        # --- Model manager ---
        "dlg_title": "Ollama model manager",
        "dlg_header": "Lightweight models (1 to 2 billion parameters) for PCs without a graphics card",
        "dlg_subheader": "They run on the processor: allow 1 to 2 GB of disk space and RAM per model.",
        "close": "Close",
        "install_log": "Installation log",
        "installed_tag": "[ Installed ]",
        "not_installed_tag": "[ Not installed ]",
        "download": "Download",
        "stop": "■ Stop",
        "log_installed": "✔ {model} installed.",
        "log_failed": "✘ Download of {model} failed: {err}",
        "log_cancelled": "■ Download of {model} stopped.",
        "model_desc_llama3.2:1b": "Meta's smallest model (≈ 1.3 GB): very fast, ideal for simple questions, "
                                  "short summaries and rephrasing.",
        "model_desc_qwen2.5:1.5b": "Alibaba's general-purpose model (≈ 1 GB): good at French and writing, "
                                   "very light on memory.",
        "model_desc_qwen2.5-coder:1.5b": "Programming-focused version (≈ 1 GB): writes, explains and fixes "
                                         "code (Python, JavaScript, etc.).",
        "model_desc_deepseek-r1:1.5b": "Reasoning model (≈ 1.1 GB): “thinks” before answering. "
                                       "Slower, but useful for logic and maths problems.",
        "model_desc_moondream:1.8b": "Tiny vision model (≈ 1.7 GB): describes an image and answers simple "
                                     "questions about a photo (attach the image with the paperclip).",
        "model_desc_gemma2:2b": "Google's model (≈ 1.6 GB): clear writing and careful explanations, "
                                "the best quality in this list for text.",

        # --- Settings tab ---
        "system_state": "System status",
        "row_ollama": "Ollama",
        "row_usage": "Ollama is using",
        "analyzing": "Analyzing...",
        "btn_install": "Install or update Ollama",
        "btn_check": "Check the service",
        "ctx_box": "Context (conversation memory)",
        "temp_box": "Creativity (temperature)",
        "lang_box": "Language",
        "lang_hint": "Interface language. The Chat will also answer in this language.",
        "tokens": "tokens",
        "ctx_desc_2048": "Fast and light on RAM. Recommended for a modest PC: "
                         "short to medium conversations.",
        "ctx_desc_4096": "Double the conversation memory (long exchanges, attached documents), "
                         "but more RAM used and slower answers.",
        "temp_name_0.5": "Precise",
        "temp_name_0.7": "Balanced",
        "temp_name_1.0": "Creative",
        "temp_desc_0.5": "Sober, stable answers: ideal for facts, code and summaries.",
        "temp_desc_0.7": "A good compromise between reliability and variety: the most common setting.",
        "temp_desc_1.0": "More varied and imaginative answers (ideas, stories), "
                         "but a higher risk of mistakes.",
        "log_label": "Execution log:",
        "log_ready": "Ready.",
        "log_setting_ctx": "[SETTING] Context: {value} tokens.",
        "log_setting_temp": "[SETTING] Creativity: temperature {value}.",
        "log_setting_lang": "[SETTING] Language: {value}.",

        "st_analysis_error": "Analysis error: {err}",
        "st_installed_active": "✔ Installed — service active",
        "st_installed_service": "⚠ Installed — service {state}",
        "st_service_missing": "not found",
        "st_not_installed": "✘ Not installed",
        "st_no_model_loaded": "— No model loaded (ask a question in the Chat tab)",
        "st_cpu_only": "CPU only",
        "st_gpu_partial": "partial GPU",
        "st_model_ram": "{name}: {size} in RAM ({where})",
        "st_unreachable": "✘ Ollama server unreachable",

        "log_exception": "[EXCEPTION] {err}",
        "log_install_start": ">>> Installing / updating Ollama...",
        "log_install_ok": "[SUCCESS] Ollama is installed and up to date!",
        "log_install_err": "[ERROR] Exited with code {code}.",
        "log_pkexec_hint": "[HELP] Administrator authentication failed or was cancelled.\n"
                           "       Enter the password in the polkit window, or check that a polkit agent\n"
                           "       is running (e.g. lxpolkit, polkit-gnome) and that your account is an administrator.",
        "log_check_start": ">>> Checking the system service...",
        "log_engine_state": "• Engine state: {state}",
        "log_service_missing": "Service 'ollama' not found.",
    },
}
