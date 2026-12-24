import tkinter as tk

SCREEN_WIDTH = 1536
SCREEN_HEIGHT = 960

root = tk.Tk()
root.title("Ariex Calibration")
root.geometry(f"{SCREEN_WIDTH}x{SCREEN_HEIGHT}")
root.attributes("-fullscreen", True)
root.configure(bg="#101820")

canvas = tk.Canvas(
    root,
    width=SCREEN_WIDTH,
    height=SCREEN_HEIGHT,
    bg="#101820",
    highlightthickness=0
)

canvas.pack(fill="both", expand=True)

points = [
    (0.10, 0.10),
    (0.90, 0.10),
    (0.10, 0.90),
    (0.90, 0.90)
]

point_radius = 12

def show_point(index):

    canvas.delete("all")

    x_ratio, y_ratio = points[index]

    x = int(SCREEN_WIDTH * x_ratio)
    y = int(SCREEN_HEIGHT * y_ratio)

    canvas.create_text(
        SCREEN_WIDTH // 2,
        40,
        text=f"Calibration point {index + 1} / 4",
        fill="white",
        font=("Arial", 20)
    )

    canvas.create_oval(
        x - point_radius,
        y - point_radius,
        x + point_radius,
        y + point_radius,
        fill="#00E5FF",
        outline=""
    )

    canvas.create_text(
        SCREEN_WIDTH // 2,
        SCREEN_HEIGHT - 40,
        text="Look directly at the dot. Press SPACE for the next point.",
        fill="white",
        font=("Arial", 14)
    )


current_point = 0

def next_point(event=None):

    global current_point

    current_point += 1

    if current_point >= len(points):
        canvas.delete("all")
        canvas.create_text(
            SCREEN_WIDTH // 2,
            SCREEN_HEIGHT // 2,
            text="Calibration interface test complete!",
            fill="white",
            font=("Arial", 24)
        )
        return

    show_point(current_point)


root.bind("<space>", next_point)
root.bind("<Escape>", lambda event: root.destroy())

show_point(current_point)

print("Press SPACE to change points.")
print("Press ESC to exit.")

root.mainloop()