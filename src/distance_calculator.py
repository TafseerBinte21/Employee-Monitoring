import numpy as np

def calculate_distance(frame, emp_point, desk_point):
    emp_x, emp_y = emp_point
    desk_x, desk_y = desk_point

    D = np.sqrt((emp_x - desk_x)**2 + (emp_y - desk_y)**2)

    img_diag = np.sqrt(frame.shape[0]**2 + frame.shape[1]**2)
    score = D / img_diag

    return score
