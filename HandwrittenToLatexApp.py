# Image to LaTeX Converter GUI
# Layout: | Image | Convert | LaTeX (Preview + Editor) |

import os
import sys
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# Converts a PIL Image into a LaTeX string (replace with your trained model)
# Params: image is a PIL Image (either the full image or the cropped selection)
# Returns: LaTeX string representing the math in the image
def convert_image_to_latex(image):
    # Placeholder output so you can test the UI before plugging in your model
    return r"\frac{-b \pm \sqrt{b^2 - 4ac}}{2a}"

# App Class
class ImageToLatexCropApp:
    # Color palette for the UI
    BG_APP = "#F3F5F9"
    BG_CARD = "#FFFFFF"
    BG_SUBTLE = "#F8FAFC"
    BORDER = "#D8DFE9"
    TEXT_DARK = "#111827"
    TEXT_GRAY = "#4B5563"
    TEXT_MUTED = "#6B7280"
    BLUE = "#2563EB"
    BLUE_HOVER = "#1D4ED8"
    BLUE_DISABLED = "#94A3B8"
    RED = "#B91C1C"
    GREEN = "#15803D"

    # Sets up window, styles, state variables, and the 3-column layout
    # Params: root is the Tk window, converter is a function(PIL.Image) -> str
    def __init__(self, root, converter=convert_image_to_latex):
        self.root = root
        self.converter = converter

        # Image held in memory and its current display transform on the canvas
        self.image = None
        self.image_name = ""
        self.photo = None
        self.display_scale = 1.0
        self.offset_x = 0
        self.offset_y = 0


        # Font size for the LaTeX preview
        self.preview_font_size = 22

        # Configure window, styles, and build the 3 columns
        self.setup_window_and_styles()
        self.build_ui()

    # Configures the window geometry and clean ttk button/frame styling
    def setup_window_and_styles(self):
        self.root.title("Image to LaTeX Converter (Region Select)")
        self.root.geometry("1240x720")
        self.root.minsize(900, 520)
        self.root.configure(bg=self.BG_APP)

        # Pick fonts that look native on macOS and Windows/Linux
        self.ui_font = "Helvetica Neue" if sys.platform == "darwin" else "Segoe UI"
        self.mono_font = "Menlo" if sys.platform == "darwin" else "Consolas"

        # Use 'clam' theme so custom button colors show properly on macOS
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("App.TFrame", background=self.BG_APP)
        style.configure("Title.TLabel", background=self.BG_SUBTLE, foreground=self.TEXT_DARK, font=(self.ui_font, 12, "bold"))

        # Primary blue Convert button style
        style.configure(
            "Primary.TButton", background=self.BLUE, foreground="#FFFFFF",
            bordercolor=self.BLUE, lightcolor=self.BLUE, darkcolor=self.BLUE,
            focuscolor="", font=(self.ui_font, 12, "bold"), padding=(18, 12),
        )
        style.map(
            "Primary.TButton",
            background=[("disabled", self.BLUE_DISABLED), ("active", self.BLUE_HOVER)],
            bordercolor=[("disabled", self.BLUE_DISABLED), ("active", self.BLUE_HOVER)],
            foreground=[("disabled", "#F8FAFC")],
        )

        # Secondary white button style for headers
        style.configure(
            "Secondary.TButton", background="#FFFFFF", foreground=self.TEXT_DARK,
            bordercolor=self.BORDER, lightcolor="#FFFFFF", darkcolor="#FFFFFF",
            focuscolor="", font=(self.ui_font, 10), padding=(10, 5),
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#EFF3F8"), ("disabled", "#F1F5F9")],
            foreground=[("disabled", "#9CA3AF")],
        )

        # Compact toolbar button style (A-, A+, Copy, Clear, Clear Selection)
        style.configure(
            "Small.TButton", background="#FFFFFF", foreground=self.TEXT_DARK,
            bordercolor=self.BORDER, lightcolor="#FFFFFF", darkcolor="#FFFFFF",
            focuscolor="", font=(self.ui_font, 9), padding=(7, 3),
        )
        style.map(
            "Small.TButton",
            background=[("active", "#EFF3F8"), ("disabled", "#F1F5F9")],
            foreground=[("disabled", "#9CA3AF")],
        )

        style.configure("App.TPanedwindow", background=self.BG_APP)

    # Creates a white bordered card frame
    # Params: parent is the container widget
    # Returns: styled tk.Frame
    def make_card(self, parent):
        return tk.Frame(parent, bg=self.BG_CARD, highlightbackground=self.BORDER, highlightthickness=1, bd=0)

    # Builds the 3-column horizontal layout: | Image | Convert | LaTeX |
    def build_ui(self):
        container = ttk.Frame(self.root, style="App.TFrame", padding=16)
        container.pack(fill=tk.BOTH, expand=True)

        # Left and right columns expand equally; center column holds the Convert button
        container.columnconfigure(0, weight=5, uniform="panels")
        container.columnconfigure(1, weight=0, minsize=165)
        container.columnconfigure(2, weight=5, uniform="panels")
        container.rowconfigure(0, weight=1)

        self.build_image_column(container)
        self.build_convert_column(container)
        self.build_latex_column(container)


    # Builds the left column: file picker, image canvas, and footer
    # Params: parent is the main 3-column container
    def build_image_column(self, parent):
        card = self.make_card(parent)
        card.grid(row=0, column=0, sticky="nsew")
        card.rowconfigure(1, weight=1)
        card.columnconfigure(0, weight=1)

        # Header row with title and Choose/Clear buttons
        header = tk.Frame(card, bg=self.BG_SUBTLE, padx=12, pady=10)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Input Image", style="Title.TLabel").grid(row=0, column=0, sticky="w")

        btns = tk.Frame(header, bg=self.BG_SUBTLE)
        btns.grid(row=0, column=1, sticky="e")
        self.clear_img_btn = ttk.Button(btns, text="Clear", style="Secondary.TButton", command=self.clear_image, state=tk.DISABLED)
        self.clear_img_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btns, text="Choose Image...", style="Secondary.TButton", command=self.pick_image).pack(side=tk.LEFT)
        tk.Frame(card, bg=self.BORDER, height=1).grid(row=0, column=0, sticky="sew")

        # Main image canvas supporting resize and click-to-open
        self.image_canvas = tk.Canvas(card, bg=self.BG_CARD, highlightthickness=0, bd=0, cursor="hand2")
        self.image_canvas.grid(row=1, column=0, sticky="nsew", padx=12, pady=12)
        self.image_canvas.bind("<Configure>", self.on_canvas_resize)
        self.image_canvas.bind("<ButtonPress-1>", self.on_canvas_click)

        # Footer displaying filename and image size
        footer = tk.Frame(card, bg=self.BG_SUBTLE, padx=12, pady=7)
        footer.grid(row=2, column=0, sticky="ew")
        tk.Frame(card, bg=self.BORDER, height=1).grid(row=2, column=0, sticky="new")
        self.info_var = tk.StringVar(value="No image selected")
        tk.Label(footer, textvariable=self.info_var, bg=self.BG_SUBTLE, fg=self.TEXT_MUTED, font=(self.ui_font, 10), anchor="w").pack(fill=tk.X)

    # Builds the center column with the Convert button, mode label, and status label
    # Params: parent is the main 3-column container
    def build_convert_column(self, parent):
        mid = ttk.Frame(parent, style="App.TFrame", padding=(14, 0))
        mid.grid(row=0, column=1, sticky="nsew")
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(0, weight=1)
        mid.rowconfigure(2, weight=1)

        box = ttk.Frame(mid, style="App.TFrame")
        box.grid(row=1, column=0, sticky="ew")
        box.columnconfigure(0, weight=1)

        self.convert_btn = ttk.Button(box, text="Convert  \u2192", style="Primary.TButton", command=self.convert, state=tk.DISABLED)
        self.convert_btn.grid(row=0, column=0, sticky="ew")

        self.mode_var = tk.StringVar(value="")
        tk.Label(box, textvariable=self.mode_var, bg=self.BG_APP, fg=self.BLUE, font=(self.ui_font, 9, "bold"), justify=tk.CENTER).grid(row=1, column=0, pady=(10, 0))

        self.status_var = tk.StringVar(value="Select an image\nto begin")
        self.status_label = tk.Label(box, textvariable=self.status_var, bg=self.BG_APP, fg=self.TEXT_MUTED, font=(self.ui_font, 10), justify=tk.CENTER)
        self.status_label.grid(row=2, column=0, pady=(6, 0))

    # Builds the right column split into LaTeX Preview (top) and LaTeX Editor (bottom)
    # Params: parent is the main 3-column container
    def build_latex_column(self, parent):
        paned = ttk.PanedWindow(parent, orient=tk.VERTICAL, style="App.TPanedwindow")
        paned.grid(row=0, column=2, sticky="nsew")

        # Top pane: white card with embedded Matplotlib canvas for in-memory LaTeX rendering
        preview_card = self.make_card(paned)
        preview_card.rowconfigure(1, weight=1)
        preview_card.columnconfigure(0, weight=1)

        p_header = tk.Frame(preview_card, bg=self.BG_SUBTLE, padx=12, pady=10)
        p_header.grid(row=0, column=0, sticky="ew")
        p_header.columnconfigure(0, weight=1)
        ttk.Label(p_header, text="LaTeX Preview", style="Title.TLabel").grid(row=0, column=0, sticky="w")

        zoom_btns = tk.Frame(p_header, bg=self.BG_SUBTLE)
        zoom_btns.grid(row=0, column=1, sticky="e")
        ttk.Button(zoom_btns, text="A-", style="Small.TButton", command=lambda: self.change_font_size(-3)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(zoom_btns, text="A+", style="Small.TButton", command=lambda: self.change_font_size(3)).pack(side=tk.LEFT)
        tk.Frame(preview_card, bg=self.BORDER, height=1).grid(row=0, column=0, sticky="sew")

        # Embed Matplotlib figure directly inside the card so LaTeX renders in memory
        self.fig = Figure(figsize=(5, 2.5), dpi=100, facecolor=self.BG_CARD)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(self.BG_CARD)
        self.ax.axis("off")
        self.latex_canvas = FigureCanvasTkAgg(self.fig, master=preview_card)
        self.latex_canvas.get_tk_widget().configure(bg=self.BG_CARD, highlightthickness=0)
        self.latex_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", padx=8, pady=8)

        # Bottom pane: editable LaTeX text box with Copy/Clear buttons
        editor_card = self.make_card(paned)
        editor_card.rowconfigure(1, weight=1)
        editor_card.columnconfigure(0, weight=1)

        e_header = tk.Frame(editor_card, bg=self.BG_SUBTLE, padx=12, pady=10)
        e_header.grid(row=0, column=0, sticky="ew")
        e_header.columnconfigure(0, weight=1)
        ttk.Label(e_header, text="LaTeX Editor", style="Title.TLabel").grid(row=0, column=0, sticky="w")

        e_btns = tk.Frame(e_header, bg=self.BG_SUBTLE)
        e_btns.grid(row=0, column=1, sticky="e")
        self.copy_btn = ttk.Button(e_btns, text="Copy", style="Small.TButton", command=self.copy_latex)
        self.copy_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(e_btns, text="Clear", style="Small.TButton", command=self.clear_latex).pack(side=tk.LEFT)
        tk.Frame(editor_card, bg=self.BORDER, height=1).grid(row=0, column=0, sticky="sew")

        editor_body = tk.Frame(editor_card, bg=self.BG_CARD)
        editor_body.grid(row=1, column=0, sticky="nsew", padx=2, pady=2)
        editor_body.rowconfigure(0, weight=1)
        editor_body.columnconfigure(0, weight=1)

        self.latex_editor = tk.Text(
            editor_body, wrap=tk.WORD, undo=True, bg=self.BG_CARD, fg=self.TEXT_DARK,
            insertbackground=self.TEXT_DARK, selectbackground="#DBEAFE", selectforeground=self.TEXT_DARK,
            font=(self.mono_font, 13), relief=tk.FLAT, bd=0, padx=12, pady=10,
            )
        self.latex_editor.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(editor_body, orient=tk.VERTICAL, command=self.latex_editor.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.latex_editor.configure(yscrollcommand=scrollbar.set)
        self.latex_editor.bind("<<Modified>>", self.on_text_changed)

        paned.add(preview_card, weight=1)
        paned.add(editor_card, weight=1)

        # Draw initial placeholder text in the preview pane
        self.render_latex()

    # Opens the system file picker and loads the chosen image
    def pick_image(self):
        start_dir = "data" if os.path.isdir("data") else "."
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Choose an Image to Convert",
            initialdir=start_dir,
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("All Files", "*.*")],
        )
        if path:
            self.load_image(path)

    # Loads an image file into memory, clears old selection, and displays it
    # Params: path is the file path to the image
    def load_image(self, path):
        # Load the image into memory as RGB
        self.image = Image.open(path).convert("RGB")
        self.image_name = os.path.basename(path)


        # Enable buttons and refresh display
        self.clear_img_btn.configure(state=tk.NORMAL)
        self.convert_btn.configure(state=tk.NORMAL)
        self.set_status("Ready to convert", self.TEXT_GRAY)
        self.update_labels()
        self.display_image()

    # Clears the loaded image and resets the left panel to empty state
    def clear_image(self):
        self.image = None
        self.image_name = ""
        self.photo = None

        self.clear_img_btn.configure(state=tk.DISABLED)
        self.convert_btn.configure(state=tk.DISABLED)
        self.set_status("Select an image\nto begin", self.TEXT_MUTED)
        self.update_labels()
        self.display_image()

    # Updates footer and center mode labels from current state
    def update_labels(self):
        if self.image is None:
            self.info_var.set("No image selected")
            self.mode_var.set("")
            return

        w, h = self.image.size
        self.info_var.set(f"{self.image_name}   \u2022   {w} \u00d7 {h} px")
        self.mode_var.set("Full image")

    # Updates the status label text and color in the center column
    # Params: text is the status string, color is a hex color
    def set_status(self, text, color):
        self.status_var.set(text)
        self.status_label.configure(fg=color)

    # Scales and draws the in-memory image (or empty placeholder) onto the left canvas
    def display_image(self):
        canvas = self.image_canvas
        canvas.delete("all")
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw <= 1 or ch <= 1:
            return

        # Draw a clean dashed drop-zone prompt when no image is loaded
        if self.image is None:
            pad = 16
            canvas.create_rectangle(pad, pad, max(pad + 1, cw - pad), max(pad + 1, ch - pad), outline="#CBD5E1", width=1.5, dash=(6, 4))
            canvas.create_text(cw / 2, ch / 2 - 12, text="No image selected", fill=self.TEXT_GRAY, font=(self.ui_font, 13, "bold"))
            canvas.create_text(cw / 2, ch / 2 + 14, text="Click here or press 'Choose Image...' to pick a file", fill=self.TEXT_MUTED, font=(self.ui_font, 10))
            return

        # Fit image proportionally inside the canvas and remember its offset/scale
        img_w, img_h = self.image.size
        self.display_scale = min(max(1, cw - 16) / img_w, max(1, ch - 16) / img_h, 2.5)
        new_w = max(1, int(img_w * self.display_scale))
        new_h = max(1, int(img_h * self.display_scale))
        self.offset_x = (cw - new_w) / 2
        self.offset_y = (ch - new_h) / 2

        resized = self.image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized)
        canvas.create_image(self.offset_x, self.offset_y, image=self.photo, anchor="nw")


    # Redraws the image whenever the canvas is resized
    # Params: _event is the Tkinter Configure event
    def on_canvas_resize(self, _event):
        self.display_image()


    # Opens the file picker if the user clicks on an empty canvas
    # Params: _event is the Tkinter mouse press event
    def on_canvas_click(self, _event):
        if self.image is None:
            self.pick_image()

    # Converts the loaded image and populates the LaTeX editor
    def convert(self):
        if self.image is None:
            return

        latex_result = self.converter(self.image)
        self.latex_editor.delete("1.0", tk.END)
        self.latex_editor.insert("1.0", latex_result)
        self.set_status("Converted!", self.GREEN)

    # Triggered whenever the text editor changes; re-renders the LaTeX preview
    # Params: _event is the Tkinter <<Modified>> event
    def on_text_changed(self, _event):
        if not self.latex_editor.edit_modified():
            return
        self.latex_editor.edit_modified(False)
        self.render_latex()

    # Renders the editor's LaTeX text directly into memory on the Matplotlib canvas
    def render_latex(self):
        latex = self.latex_editor.get("1.0", "end-1c").strip()

        # Clear previous drawing
        self.ax.clear()
        self.ax.set_facecolor(self.BG_CARD)
        self.ax.axis("off")

        # Show clean placeholder text if editor is empty
        if not latex:
            self.ax.text(0.5, 0.5, "Rendered LaTeX preview will appear here", fontsize=11, color=self.TEXT_MUTED, ha="center", va="center")
            self.latex_canvas.draw()
            return

        # Wrap raw expression in $...$ and render with Computer Modern math font
        expr = latex if latex.startswith("$") and latex.endswith("$") else f"${latex}$"
        try:
            self.ax.text(0.5, 0.5, expr, fontsize=self.preview_font_size, color=self.TEXT_DARK, ha="center", va="center", math_fontfamily="cm")
            self.latex_canvas.draw()
        except Exception:
            # Display a friendly inline error while the user is mid-edit
            self.ax.clear()
            self.ax.set_facecolor(self.BG_CARD)
            self.ax.axis("off")
            self.ax.text(0.5, 0.5, "Unable to render LaTeX", fontsize=12, color=self.RED, ha="center", va="center")
            self.latex_canvas.draw()

    # Adjusts the LaTeX preview font size and re-renders
    # Params: delta is the change in font points (e.g. +3 or -3)
    def change_font_size(self, delta):
        self.preview_font_size = max(12, min(42, self.preview_font_size + delta))
        self.render_latex()

    # Copies the current LaTeX editor content to the clipboard
    def copy_latex(self):
        text = self.latex_editor.get("1.0", "end-1c")
        if not text.strip():
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.copy_btn.configure(text="Copied!")
        self.root.after(1500, lambda: self.copy_btn.configure(text="Copy"))

    # Clears the LaTeX editor and preview
    def clear_latex(self):
        self.latex_editor.delete("1.0", tk.END)

# Starts the Tkinter application
def main():
    root = tk.Tk()
    ImageToLatexCropApp(root, converter=convert_image_to_latex)
    root.mainloop()


if __name__ == "__main__":
    main()
