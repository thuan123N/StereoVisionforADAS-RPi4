CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wno-deprecated
OPENCV   := $(shell pkg-config --cflags --libs opencv4)
SRCS     := $(wildcard *.cpp)
OBJS     := $(SRCS:.cpp=.o)

stereovisionforadas: $(OBJS)
	$(CXX) -o $@ $^ $(OPENCV)
%.o: %.cpp $(wildcard *.h include/*.h)
	$(CXX) $(CXXFLAGS) $(shell pkg-config --cflags opencv4) -c $< -o $@
clean:
	rm -f $(OBJS) stereovisionforadas
.PHONY: clean
