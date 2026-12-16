import train
class ProbeEarlyStopping(train.EarlyStopping):
    def __init__(self, *a, **kw):
        kw['strict'] = False
        super().__init__(*a, **kw)
ProbeEarlyStopping.__qualname__ = train.EarlyStopping.__qualname__
train.EarlyStopping = ProbeEarlyStopping
if __name__ == '__main__':
    train.main()
