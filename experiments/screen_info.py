import tkinter as tk

root = tk.Tk()

screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()

print("Screen width:", screen_width, "pixels")
print("Screen height:", screen_height, "pixels")

root.destroy()