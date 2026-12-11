# Image to LaTeX Converter GUI with region/square selection
# Layout: | Image | Convert | LaTeX (Preview + Editor) |

import os
import sys
import tkinter as tk
import numpy as np
import svm_model
import prop_model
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

        # Two corner coordinates of the selected box in original image pixels
        self.sel_start = None
        self.sel_end = None
        self.drag_start_canvas = None
        self.lock_square = tk.BooleanVar(value=False)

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
        style.configure("Header.TCheckbutton", background=self.BG_SUBTLE, foreground=self.TEXT_GRAY, font=(self.ui_font, 9))
        style.map("Header.TCheckbutton", background=[("active", self.BG_SUBTLE)])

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

    # Builds the left column: file picker, selection toolbar, image canvas, and footer
    # Params: parent is the main 3-column container
    def build_image_column(self, parent):
        card = self.make_card(parent)
        card.grid(row=0, column=0, sticky="nsew")
        card.rowconfigure(2, weight=1)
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

        # Selection toolbar row with hint, 1:1 square toggle, and Clear Selection button
        sel_bar = tk.Frame(card, bg=self.BG_SUBTLE, padx=12, pady=6)
        sel_bar.grid(row=1, column=0, sticky="ew")
        sel_bar.columnconfigure(0, weight=1)

        self.hint_var = tk.StringVar(value="Drag on image to select a box (optional)")
        tk.Label(sel_bar, textvariable=self.hint_var, bg=self.BG_SUBTLE, fg=self.TEXT_MUTED, font=(self.ui_font, 9)).grid(row=0, column=0, sticky="w")

        sel_btns = tk.Frame(sel_bar, bg=self.BG_SUBTLE)
        sel_btns.grid(row=0, column=1, sticky="e")
        ttk.Checkbutton(sel_btns, text="Lock 1:1 square", variable=self.lock_square, style="Header.TCheckbutton").pack(side=tk.LEFT, padx=(0, 8))
        self.clear_sel_btn = ttk.Button(sel_btns, text="Clear Selection", style="Small.TButton", command=self.clear_selection, state=tk.DISABLED)
        self.clear_sel_btn.pack(side=tk.LEFT)
        tk.Frame(card, bg=self.BORDER, height=1).grid(row=1, column=0, sticky="sew")

        # Main image canvas supporting resize and click-and-drag selection
        self.image_canvas = tk.Canvas(card, bg=self.BG_CARD, highlightthickness=0, bd=0, cursor="hand2")
        self.image_canvas.grid(row=2, column=0, sticky="nsew", padx=12, pady=12)
        self.image_canvas.bind("<Configure>", self.on_canvas_resize)
        self.image_canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.image_canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.image_canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        # Footer displaying filename, image size, and active selection size
        footer = tk.Frame(card, bg=self.BG_SUBTLE, padx=12, pady=7)
        footer.grid(row=3, column=0, sticky="ew")
        tk.Frame(card, bg=self.BORDER, height=1).grid(row=3, column=0, sticky="new")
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

        # Reset any old selection coordinates
        self.sel_start = None
        self.sel_end = None
        self.drag_start_canvas = None

        # Enable buttons, switch cursor to crosshair, and refresh display
        self.clear_img_btn.configure(state=tk.NORMAL)
        self.clear_sel_btn.configure(state=tk.DISABLED)
        self.convert_btn.configure(state=tk.NORMAL)
        self.image_canvas.configure(cursor="crosshair")
        self.set_status("Ready to convert", self.TEXT_GRAY)
        self.update_labels()
        self.display_image()

    # Clears the loaded image and resets the left panel to empty state
    def clear_image(self):
        self.image = None
        self.image_name = ""
        self.photo = None
        self.sel_start = None
        self.sel_end = None
        self.drag_start_canvas = None

        self.clear_img_btn.configure(state=tk.DISABLED)
        self.clear_sel_btn.configure(state=tk.DISABLED)
        self.convert_btn.configure(state=tk.DISABLED)
        self.image_canvas.configure(cursor="hand2")
        self.set_status("Select an image\nto begin", self.TEXT_MUTED)
        self.update_labels()
        self.display_image()

    # Clears the active selection box so Convert uses the full image again
    def clear_selection(self):
        self.sel_start = None
        self.sel_end = None
        self.clear_sel_btn.configure(state=tk.DISABLED)
        self.update_labels()
        self.display_image()

    # Updates footer, selection hint, and center mode labels from current state
    def update_labels(self):
        if self.image is None:
            self.info_var.set("No image selected")
            self.hint_var.set("Drag on image to select a box (optional)")
            self.mode_var.set("")
            return

        w, h = self.image.size
        if self.sel_start and self.sel_end:
            sw = self.sel_end[0] - self.sel_start[0]
            sh = self.sel_end[1] - self.sel_start[1]
            self.info_var.set(f"{self.image_name}  ({w} \u00d7 {h})   \u2022   Selection: {sw} \u00d7 {sh} px")
            self.hint_var.set(f"Box selected ({sw} \u00d7 {sh} px) — drag again to reselect")
            self.mode_var.set(f"Selection\n({sw} \u00d7 {sh} px)")
        else:
            self.info_var.set(f"{self.image_name}   \u2022   {w} \u00d7 {h} px")
            self.hint_var.set("Drag on image to select a box (optional)")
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

        # Redraw the selection rectangle on top if one is active
        if self.sel_start and self.sel_end:
            self.draw_selection_box(self.sel_start, self.sel_end)

    # Draws the blue selection box, corner handles, and W x H badge on the image canvas
    # Params: start is (x1, y1) and end is (x2, y2) in original image coordinates
    def draw_selection_box(self, start, end):
        canvas = self.image_canvas
        canvas.delete("sel")

        # Map the 2 image corners to canvas coordinates
        cx1, cy1 = self.image_to_canvas(start[0], start[1])
        cx2, cy2 = self.image_to_canvas(end[0], end[1])

        # Draw outer blue border and inner white dashed border
        canvas.create_rectangle(cx1, cy1, cx2, cy2, outline=self.BLUE, width=2, tags="sel")
        canvas.create_rectangle(cx1 + 1, cy1 + 1, cx2 - 1, cy2 - 1, outline="#FFFFFF", width=1, dash=(4, 4), tags="sel")

        # Draw small corner handles
        r = 3.5
        for hx, hy in ((cx1, cy1), (cx2, cy1), (cx1, cy2), (cx2, cy2)):
            canvas.create_rectangle(hx - r, hy - r, hx + r, hy + r, fill="#FFFFFF", outline=self.BLUE, width=1.5, tags="sel")

        # Draw pixel dimension badge near top-left corner
        sw, sh = abs(end[0] - start[0]), abs(end[1] - start[1])
        if sw >= 6 and sh >= 6:
            badge_y = min(cy1, cy2) - 12 if min(cy1, cy2) >= 22 else min(cy1, cy2) + 14
            txt = canvas.create_text(min(cx1, cx2) + 4, badge_y, text=f"{sw} \u00d7 {sh}", fill="#FFFFFF", font=(self.ui_font, 9, "bold"), anchor="w", tags="sel")
            bbox = canvas.bbox(txt)
            if bbox:
                bg = canvas.create_rectangle(bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2, fill=self.BLUE, outline="", tags="sel")
                canvas.tag_lower(bg, txt)

    # Redraws the image whenever the canvas is resized
    # Params: _event is the Tkinter Configure event
    def on_canvas_resize(self, _event):
        self.display_image()

    # Converts a canvas point into clamped original image pixel coordinates
    # Params: cx and cy are coordinates on the canvas
    # Returns: tuple (ix, iy) in original image pixels
    def canvas_to_image(self, cx, cy):
        img_w, img_h = self.image.size
        ix = max(0, min(img_w, int(round((cx - self.offset_x) / self.display_scale))))
        iy = max(0, min(img_h, int(round((cy - self.offset_y) / self.display_scale))))
        return ix, iy

    # Converts original image pixel coordinates into canvas coordinates
    # Params: ix and iy are coordinates in original image pixels
    # Returns: tuple (cx, cy) on the canvas
    def image_to_canvas(self, ix, iy):
        return self.offset_x + ix * self.display_scale, self.offset_y + iy * self.display_scale

    # Computes normalized (start, end) image corners from the drag anchor and mouse event
    # Params: event is the Tkinter mouse event
    # Returns: tuple ((x1, y1), (x2, y2)) in original image pixels
    def get_drag_corners(self, event):
        ax, ay = self.drag_start_canvas
        cx, cy = self.canvas_to_image(event.x, event.y)
        img_w, img_h = self.image.size

        # Lock to a 1:1 square if checkbox is checked or Shift is held
        if self.lock_square.get() or bool(event.state & 0x0001):
            dx, dy = cx - ax, cy - ay
            sx = 1 if dx >= 0 else -1
            sy = 1 if dy >= 0 else -1
            max_side = min((img_w - ax) if sx > 0 else ax, (img_h - ay) if sy > 0 else ay)
            side = min(max(abs(dx), abs(dy)), max_side)
            cx, cy = ax + sx * side, ay + sy * side

        return (min(ax, cx), min(ay, cy)), (max(ax, cx), max(ay, cy))

    # Starts a selection drag, or opens the file picker if no image is loaded
    # Params: event is the Tkinter mouse press event
    def on_mouse_down(self, event):
        if self.image is None:
            self.pick_image()
            return

        # Record starting corner in original image pixel coordinates
        self.drag_start_canvas = self.canvas_to_image(event.x, event.y)
        self.image_canvas.delete("sel")

    # Updates the live selection rectangle while the user drags the mouse
    # Params: event is the Tkinter mouse motion event
    def on_mouse_drag(self, event):
        if self.image is None or self.drag_start_canvas is None:
            return
        start, end = self.get_drag_corners(event)
        self.draw_selection_box(start, end)

    # Finalizes the 2 corner coordinates on mouse release
    # Params: event is the Tkinter mouse release event
    def on_mouse_up(self, event):
        if self.image is None or self.drag_start_canvas is None:
            return

        start, end = self.get_drag_corners(event)
        self.drag_start_canvas = None

        # Ignore tiny clicks; otherwise store the 2 edge coordinates
        if (end[0] - start[0]) < 6 or (end[1] - start[1]) < 6:
            self.clear_selection()
            return

        self.sel_start = start
        self.sel_end = end
        self.clear_sel_btn.configure(state=tk.NORMAL)
        self.update_labels()
        self.draw_selection_box(start, end)

    # Crops the image in memory if a box is selected, converts it, and populates the editor
    def convert(self):
        if self.image is None:
            return

        # Crop using the 2 edge coordinates if selected, otherwise pass the full image
        if self.sel_start and self.sel_end:
            box = (self.sel_start[0], self.sel_start[1], self.sel_end[0], self.sel_end[1])
            target_image = self.image.crop(box)
            done_msg = "Converted selection!"
        else:
            target_image = self.image
            done_msg = "Converted!"

        # Feed the PIL Image directly into the converter function
        #latex_result = self.converter(target_image)
        img = np.asarray(target_image.convert("L"), dtype=np.float32) / 255.0
        if float(np.median(img)) > 0.5:
            img = 1.0 - img
        max_val = float(img.max())
        if max_val > 1e-6:
            img = img / max_val
        img = np.clip(img, 0.0, 1.0)
        latex_result = self.converter(img)

        # Put returned LaTeX into the editor (triggers <<Modified>> to re-render preview)
        self.latex_editor.delete("1.0", tk.END)
        self.latex_editor.insert("1.0", latex_result)
        self.set_status(done_msg, self.GREEN)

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
    #model = svm_model.train_model()
    model1 = svm_model.load_model("svm_model.pkl")
    model2 = prop_model.load_model("prop_model.pkl")
    def predict_on_model(image):
        return svm_model.predict_equation(model1, np.asarray(image))
        #return prop_model.predict_equation(model2, np.asarray(image))
    root = tk.Tk()
    ImageToLatexCropApp(root, converter=predict_on_model)
    root.mainloop()


if __name__ == "__main__":
    main()
