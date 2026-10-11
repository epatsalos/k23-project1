CXX = g++
CXXFLAGS = −std=c++20 −O2 −Wall −Wextra −Wpedantic
OBJ = main.o stack.o
app: $(OBJ)
$(CXX) −o $@ $^
%.o: %.cpp
$(CXX) $(CXXFLAGS) −c $< −o $@
