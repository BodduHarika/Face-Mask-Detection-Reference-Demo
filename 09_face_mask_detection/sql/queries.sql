-- SQLite: run against outputs/data.sqlite
SELECT actual,predicted,COUNT(*) AS images FROM records GROUP BY actual,predicted;