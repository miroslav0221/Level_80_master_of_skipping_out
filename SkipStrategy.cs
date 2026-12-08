public sealed class SkipStrategy : ISkipStrategy
{
    private const int SubjectCount = 6;
    private const int SemesterLength = 100;
    private const double RandomAskProbability = 0.5;
    private const double RuleTypePrior = 1.0 / 3;

    private const sbyte No = 0;
    private const sbyte Yes = 1;
    private const sbyte Unknown = -1;
    
    private static readonly int[] HypA;
    private static readonly int[] HypB;
    private static readonly double[] HypPrior;

    private readonly double[] _randomWeight = new double[SubjectCount];
    private readonly double[][] _hypWeight = new double[SubjectCount][];
    private readonly int[] _observedDays = new int[SubjectCount];
    private readonly int[] _notAskedDays = new int[SubjectCount];
    private readonly Dictionary<int, bool[]> _decisions = new Dictionary<int, bool[]>();
    private sbyte[] _yesterday = new sbyte[SubjectCount];
    private bool _started;
    private int _firstDay;
    private int _lastDay;
    private int _nextDayToAbsorb;
    private int _skips;

    static SkipStrategy()
    {
        var a = new List<int>();
        var b = new List<int>();
        var prior = new List<double>();

        for (int i = 0; i < SubjectCount; i++)
        {
            a.Add(i);
            b.Add(-1);
            prior.Add(RuleTypePrior / SubjectCount);
        }

        int pairs = SubjectCount * (SubjectCount - 1) / 2;
        for (int i = 0; i < SubjectCount; i++)
        {
            for (int j = i + 1; j < SubjectCount; j++)
            {
                a.Add(i);
                b.Add(j);
                prior.Add(RuleTypePrior / pairs);
            }
        }

        HypA = a.ToArray();
        HypB = b.ToArray();
        HypPrior = prior.ToArray();
    }

    public SkipStrategy()
    {
        for (int x = 0; x < SubjectCount; x++)
        {
            _hypWeight[x] = new double[HypPrior.Length];
        }
    }

    public string Name => "Bayesian Skipper";

    public bool[] DecideDay(int day, IReadOnlyStudentHistory history)
    {
        // Один экземпляр может использоваться для многих семестров: новый семестр
        // распознаётся по тому, что номер дня не вырос.
        if (!_started || day <= _lastDay)
        {
            StartSemester(day);
        }

        for (; _nextDayToAbsorb < day; _nextDayToAbsorb++)
        {
            Absorb(_nextDayToAbsorb, history);
        }

        _lastDay = day;

        bool[] attend = Decide(day);
        _decisions[day] = (bool[])attend.Clone();
        return attend;
    }

    private void StartSemester(int firstDay)
    {
        _started = true;
        _firstDay = firstDay;
        _lastDay = firstDay - 1;
        _nextDayToAbsorb = firstDay;
        _skips = 0;
        _decisions.Clear();
        // В первый день считается, что вчера никого не спрашивали
        _yesterday = new sbyte[SubjectCount];

        for (int x = 0; x < SubjectCount; x++)
        {
            _randomWeight[x] = RuleTypePrior;
            Array.Copy(HypPrior, _hypWeight[x], HypPrior.Length);
            _observedDays[x] = 0;
            _notAskedDays[x] = 0;
        }
    }

    // Восстанавливает, где спрашивали в прошедший день, и обновляет гипотезы.
    private void Absorb(int day, IReadOnlyStudentHistory history)
    {
        _decisions.TryGetValue(day, out bool[]? myDecision);
        var today = new sbyte[SubjectCount];

        for (int x = 0; x < SubjectCount; x++)
        {
            today[x] = Observe(day, x, myDecision, history);
            if (today[x] == No && myDecision != null && !myDecision[x])
            {
                _skips++;
            }
        }

        for (int x = 0; x < SubjectCount; x++)
        {
            if (today[x] != Unknown)
            {
                Update(x, today[x]);
            }
        }

        _yesterday = today;
    }

    private static sbyte Observe(int day, int subject, bool[]? myDecision, IReadOnlyStudentHistory history)
    {
        try
        {
            bool attended = history.Attended(day, (Subject)subject);

            if (myDecision == null)
            {
                // Нас не спрашивали о решении на этот день — полагаемся только на историю
                return attended ? ToState(history.WasAsked(day, (Subject)subject)) : Unknown;
            }

            if (myDecision[subject] != attended)
            {
                // История расходится с нашим решением — такому дню не доверяем
                return Unknown;
            }

            // Прогулял и всё ещё учится — значит, не спросили
            return attended ? ToState(history.WasAsked(day, (Subject)subject)) : No;
        }
        catch (Exception)
        {
            return Unknown;
        }
    }

    private static sbyte ToState(bool? asked) => asked switch
    {
        true => Yes,
        false => No,
        null => Unknown
    };

    private void Update(int teacher, sbyte asked)
    {
        _observedDays[teacher]++;
        if (asked == No)
        {
            _notAskedDays[teacher]++;
        }

        double[] weights = _hypWeight[teacher];
        _randomWeight[teacher] *= RandomAskProbability;

        double total = _randomWeight[teacher];
        for (int h = 0; h < weights.Length; h++)
        {
            if (weights[h] == 0)
            {
                continue;
            }

            sbyte predicted = Predict(h, _yesterday);
            if (predicted != Unknown && predicted != asked)
            {
                weights[h] = 0;
            }
            total += weights[h];
        }

        if (total <= 0)
        {
            // Ни одна гипотеза не объясняет наблюдения — считаем преподавателя непредсказуемым
            _randomWeight[teacher] = 1;
            return;
        }

        _randomWeight[teacher] /= total;
        for (int h = 0; h < weights.Length; h++)
        {
            weights[h] /= total;
        }
    }

    private static sbyte Predict(int hypothesis, sbyte[] yesterday)
    {
        sbyte a = yesterday[HypA[hypothesis]];
        if (HypB[hypothesis] < 0)
        {
            return a;
        }

        sbyte b = yesterday[HypB[hypothesis]];
        if (a == Unknown || b == Unknown)
        {
            return Unknown;
        }
        return a != b ? Yes : No;
    }

    private double AskProbability(int teacher)
    {
        double ask = _randomWeight[teacher] * RandomAskProbability;
        double total = _randomWeight[teacher];
        double[] weights = _hypWeight[teacher];

        for (int h = 0; h < weights.Length; h++)
        {
            if (weights[h] == 0)
            {
                continue;
            }

            total += weights[h];
            // Неизвестный исход считаем опасным
            if (Predict(h, _yesterday) != No)
            {
                ask += weights[h];
            }
        }

        return ask / total;
    }

    private bool[] Decide(int day)
    {
        var attend = new bool[SubjectCount];
        var askProbability = new double[SubjectCount];
        double expectedSkipsPerDay = 0;

        for (int x = 0; x < SubjectCount; x++)
        {
            attend[x] = true;
            askProbability[x] = AskProbability(x);
            double deterministic = 1 - _randomWeight[x];
            expectedSkipsPerDay += deterministic * (_notAskedDays[x] + 1.0) / (_observedDays[x] + 2.0);
        }

        int dayIndex = day - _firstDay;
        int remainingDays = Math.Max(0, SemesterLength - dayIndex - 1);

        // При вылете теряется всё: накопленное (с сегодняшним пирожком) и всё, что ещё можно набрать
        double atStake = dayIndex + 1 + _skips + remainingDays * (1 + expectedSkipsPerDay);

        // Жадно добавляем самые безопасные пары, пока ожидаемый итог растёт
        int[] order = Enumerable.Range(0, SubjectCount).OrderBy(x => askProbability[x]).ToArray();
        double survival = 1;
        double best = atStake;
        int skipped = 0;

        foreach (int x in order)
        {
            double candidate = survival * (1 - askProbability[x]) * (atStake + skipped + 1);
            if (candidate <= best)
            {
                break;
            }

            survival *= 1 - askProbability[x];
            skipped++;
            best = candidate;
            attend[x] = false;
        }

        return attend;
    }
}
