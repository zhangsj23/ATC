from matplotlib import pyplot as plt


def plot_points(points):
    # Unpack the list of points into x and y coordinates
    x, y = zip(*points)
    # Create a scatter plot
    plt.scatter(x, y)
    # Add labels to axes
    plt.xlabel('X axis')
    plt.ylabel('Y axis')
    # Add title to the plot
    plt.title('Scatter Plot of Points')
    # Show the plot
    plt.show()