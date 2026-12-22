---
titolo_ricerca: "Dosare il ragionamento: quanto costa pensare"
descrizione: "Quanto ragionamento serve a una domanda e quanto ne scrive un
  modello: il costo dei token, il ragionare troppo sulle domande facili, la
  ricompensa che accorcia le catene, la distillazione in un modello piccolo e
  chi decide la dose."
---
# Dosare il ragionamento: quanto costa pensare, e chi decide quanto

A un modello che ragiona si chiede quanto fa 2 più 3. La risposta, 5, compare
dopo 39 token. Poi il modello continua a risolvere e a ricontrollare, e si
ferma solo dopo tredici soluzioni e 901 token. È l’esempio con cui Chen e
colleghi aprono il loro studio sul ragionare troppo, in inglese *overthinking*,
dei modelli ragionanti {cite}`chen2024overthinking`: nel loro conto 39 token su
901, il 4,3%, sono serviti a trovare la risposta, e gli altri 862 a ripeterla.

Il {doc}`rinforzo con ricompense verificabili
</Ragionamento/rinforzo-verificabile>` insegna a un modello a spendere calcolo
scrivendo token di ragionamento, e la sezione su come {doc}`spendere il calcolo
</Ragionamento/spendere-il-calcolo>` ha mostrato che spenderlo rende, fino a un
punto. Resta da stabilire quanto
spenderne per ciascuna domanda, perché ogni token si paga: in denaro, in attesa
e in spazio nella {doc}`finestra di contesto </Agenti/context-engineering>`.

Per dosare il ragionamento bisogna prima misurare dove il calcolo è sprecato, e
la misura mostra che un tetto di lunghezza non basta. Poi si può addestrare il
modello a fermarsi da sé, con una ricompensa che premia le catene corte;
trasferire le catene in un modello più piccolo, che costa meno per token; e
lasciare la dose a chi usa il modello.

## Quanti token servono, e quanti se ne scrivono

Un ragionamento di $T$ token costa $q\,T$, dove $q$ è il prezzo di un token
come lo fattura chi serve il modello (il calcolo vero cresce più che in
proporzione, perché ogni token nuovo consulta tutti i precedenti). Il
rendimento è un altro conto: ogni domanda $x$ richiede un certo numero di
token, $T_{\min}(x)$, e molto sotto quella soglia la risposta non arriva. Il
modello non sa quanto valga $T_{\min}$ per la domanda che ha davanti, e nel
dubbio continua a scrivere. Ne esce una catena in due parti: la soluzione che
porta alla risposta, e quello che viene dopo, cioè le soluzioni riscritte e
ricontrollate (si chiama *soluzione* ogni tratto della catena che arriva a una
risposta esplicita). La seconda parte può servire, quando la prima ha sbagliato
strada, e può non servire a niente. Il tetto di lunghezza $L_{\max}$ e il
*budget forcing* della sezione sullo {doc}`spendere il calcolo
</Ragionamento/spendere-il-calcolo>` tagliano la catena senza distinguere le
due parti.

`````{tab} Elementare

Il tassametro di un taxi scatta a ogni metro, e quello di un modello che
ragiona scatta a ogni token scritto. Su cento corse, settanta sono brevi, e per
ciascuna bastano un paio di centinaia di scatti; trenta sono lunghe, da
millecinquecento a seimila. Il tassista non sa in anticipo quanto sia lontana
la meta: guida e a ogni incrocio si chiede se è arrivato. Ha anche un vizio.
Appena si ferma a un indirizzo rifà il giro dell’isolato per essere sicuro che
fosse quello, con il tassametro che continua a scattare.

Sulle corse brevi il giro è la parte più grossa del conto. In media il
tassametro scatta 873 volte, e il 69,4% degli scatti arriva dopo che la meta è
già raggiunta. Sulle lunghe scatta 7.384 volte, e dopo l’arrivo ne viene il
30,4%: il giro pesa meno, e a volte serve, perché una volta su due il tassista
si ferma al civico sbagliato e solo il giro glielo può far scoprire. Qualche
corsa lunga all’indirizzo giusto non arriva mai, e si porta via un altro 16,9%
degli scatti.

Il cliente può mettere un tetto: «non più di mille scatti». Una corsa breve
arriva comunque, spesso con il giro tagliato; una lunga si interrompe a metà
strada, e il cliente scende dove si trova. Con quel tetto arrivano 70,1 corse
su cento e il conto medio è di 822 scatti; senza tetto arrivano 92,7 su cento e
il conto è di 2.795. Quale dei due conviene dipende da quanto vale per te
arrivare. Se arrivare vale per te quanto 5.000 scatti pagati, il guadagno
netto di una corsa è quel valore per la quota di corse arrivate, meno il conto:
con il tetto $5.000 \times 0{,}701 - 822 = 2.683$, senza tetto 1.837. Il tetto
conviene, perché le corse lunghe costano più di quanto rendano. Se arrivare
vale 20.000, rinunciare alle lunghe costa troppo, e senza tetto guadagni 15.735
contro 13.198.

Il tassista ideale si ferma al primo arrivo giusto: 1.705 scatti e 92,7 corse
su cento, cioè 16.825 di guadagno netto con la corsa a 20.000, 1.090 in più che
senza tetto. Per farlo dovrebbe sapere di essere arrivato all’indirizzo
giusto, e il tassista questo lo scopre solo con il giro. La scorciatoia di
fermarsi sempre al primo arrivo, senza giro, porta a destinazione 81,4 corse su
cento, perché sulle lunghe sbaglia civico una volta su due e nessuno glielo fa
notare. [Un tetto uguale per tutti taglia con lo stesso colpo il giro inutile
e la corsa lunga]{.pt-matita}.

`````

`````{tab} Superiore

Sia $\nu$ il valore di una risposta giusta, nella stessa unità del prezzo $q$ di
un token. Una politica di arresto $\phi$, cioè la regola che decide quando la
catena si ferma, ha vantaggio netto

$$
U(\phi) = \nu\, s(\phi) - q\,\mathbb{E}[T_\phi],
$$

dove $s(\phi)$ è la probabilità che la risposta sia giusta e $T_\phi$ i token
scritti quando $\phi$ ferma la catena. Una politica ne batte un’altra se
$\nu\,\Delta s > q\,\Delta T$, la stessa disuguaglianza che il capitolo
sull’harness scriverà nel {doc}`conto di un compito </Harness/il-conto>` per un
intervento di un agente, qui applicata a un solo ragionamento.

La catena è una sequenza di soluzioni di lunghezza $T^{(1)}, \dots, T^{(n)}$,
ciascuna giusta o sbagliata, e la risposta è giusta se lo è almeno una. La
convenzione suppone che il modello sappia riconoscere, fra le proprie
soluzioni, quella giusta, cioè un verificatore interno perfetto, e gonfia il
valore delle catene lunghe. Detto $k^\star$ l’indice della prima soluzione
giusta, $\hat{T} = \sum_{k \le k^\star} T^{(k)}$ sono i token scritti fino a
lì, e $\hat{T} = T$ se nessuna lo è. Le politiche confrontate sono tre. Il
tetto $L_{\max}$ scrive $\min(T, L_{\max})$ token e conta soltanto le
soluzioni che finiscono sotto il tetto. La prima soluzione sempre ha
$s = \Pr[\text{la prima è giusta}]$. Fermarsi alla prima giusta scrive
$\hat{T}$ token con lo stesso $s$ della catena intera, e il risparmio
$q\,\mathbb{E}[T - \hat{T}]$ è il massimo fra le regole che non sanno in
anticipo se la catena arriverà a una risposta giusta, e quindi la scrivono per
intero quando non ci arriva.

Quella regola, però, richiede di conoscere $k^\star$, cioè di applicare a ogni
soluzione il verificatore esatto $R(x, y)$ della sezione sui
{doc}`verificatori </Ragionamento/verificatori>`, e un verificatore esterno un
modello in produzione di norma non lo ha. Il tetto agisce sulla posizione e non
sul contenuto: taglia la coda dove $T > L_{\max}$, ma toglie anche tutte le
risposte che richiedono $T_{\min} > L_{\max}$. Al crescere di $\nu/q$ il tetto
che conviene sale, fino a non convenire più.

`````

Il programma costruisce quattromila domande, il 70% facili, e per ciascuna una
catena di soluzioni. Le quote e le lunghezze sono ipotesi della prova, scelte
per dare il caso, e non misure di un modello: contano i rapporti fra le
politiche di arresto, cioè fra le regole che decidono quando la catena si
ferma. Le confronta per due valori $\nu$ di una risposta giusta, 5.000 e 20.000
token (con il prezzo di un token $q = 1$). Poi stampa, per le domande facili e
per le difficili, quanta parte dei token viene dopo la prima soluzione giusta,
la *coda*, e quanta sta in catene che non ne contengono nessuna.

```python
import random

random.seed(11)
N = 4000                                    # domande della prova
QUOTA_FACILI = 0.7                          # sette domande su dieci sono facili
VALORI = (5000, 20000)                      # nu: quanto vale una risposta giusta, in token (q = 1)

def catena(facile):
    """Una catena è una lista di soluzioni (token, giusta?): la prima porta alla risposta,
    le altre la rifanno o la ricontrollano. La risposta è giusta se una soluzione lo è."""
    t_min = random.randint(100, 400) if facile else random.randint(1500, 6000)   # token che la domanda richiede
    n = random.randint(2, 5) if facile else random.randint(1, 3)                 # soluzioni scritte
    sol = []
    for k in range(n):
        giusta = random.random() < ((0.95 if facile else 0.5) if k == 0 else 0.7)
        sol.append((int(t_min * random.uniform(0.8, 1.2)), giusta))
    return sol

facili = [random.random() < QUOTA_FACILI for _ in range(N)]
catene = [catena(f) for f in facili]

def con_tetto(sol, tetto):
    """Token scritti e successo se la catena si ferma al tetto (None: nessun tetto)."""
    scritti, giusta = 0, False
    for lung, ok in sol:
        if tetto is not None and scritti + lung > tetto:
            return tetto, giusta                 # il tetto taglia a metà questa soluzione
        scritti += lung
        giusta = giusta or ok
    return scritti, giusta

def alla_prima_giusta(sol):
    scritti = 0
    for lung, ok in sol:
        scritti += lung
        if ok:
            return scritti, True
    return scritti, False

politiche = {"nessun tetto": [con_tetto(s, None) for s in catene]}
for tetto in (500, 1000, 2000, 4000, 8000):
    politiche[f"tetto di {tetto} token"] = [con_tetto(s, tetto) for s in catene]
politiche["prima soluzione, sempre"] = [(s[0][0], s[0][1]) for s in catene]
politiche["fino alla prima giusta"] = [alla_prima_giusta(s) for s in catene]

print(f"{'politica':26s} {'risolte':>8s} {'token':>7s}" + "".join(f"  netto nu={v}" for v in VALORI))
netti = {v: {} for v in VALORI}
for nome, esiti in politiche.items():
    tok = sum(t for t, _ in esiti) / N
    ok = sum(g for _, g in esiti) / N
    for v in VALORI:
        netti[v][nome] = v * ok - tok            # U = nu * s - q * token
    print(f"{nome:26s} {ok:8.1%} {tok:7.0f}" + "".join(f"  {netti[v][nome]:11.0f}" for v in VALORI))

realizzabili = [n for n in politiche if n != "fino alla prima giusta"]
for v in VALORI:
    print(f"valore {v}: la politica migliore fra quelle realizzabili è «{max(realizzabili, key=netti[v].get)}»")

for nome, classe in (("facili", True), ("difficili", False)):
    sub = [s for s, f in zip(catene, facili) if f == classe]
    scritti = sum(con_tetto(s, None)[0] for s in sub)
    coda = sum(con_tetto(s, None)[0] - alla_prima_giusta(s)[0] for s in sub)      # token dopo la prima giusta
    mai = sum(con_tetto(s, None)[0] for s in sub if not alla_prima_giusta(s)[1])   # catene senza soluzioni giuste
    print(f"domande {nome}: {len(sub)}, token per domanda {scritti / len(sub):.0f}, dopo la prima giusta {coda / scritti:.1%}, "
          f"in catene mai giuste {mai / scritti:.1%}; coda per domanda della prova {coda / N:.0f}")
```

```text
politica                    risolte   token  netto nu=5000  netto nu=20000
nessun tetto                  92.7%    2795         1837        15735
tetto di 500 token            68.1%     481         2925        13144
tetto di 1000 token           70.1%     822         2683        13198
tetto di 2000 token           72.0%    1202         2398        13198
tetto di 4000 token           80.0%    1716         2284        14284
tetto di 8000 token           89.1%    2365         2093        15465
prima soluzione, sempre       81.4%    1263         2806        15012
fino alla prima giusta        92.7%    1705         2927        16825
valore 5000: la politica migliore fra quelle realizzabili è «tetto di 500 token»
valore 20000: la politica migliore fra quelle realizzabili è «nessun tetto»
domande facili: 2819, token per domanda 873, dopo la prima giusta 69.4%, in catene mai giuste 0.2%; coda per domanda della prova 427
domande difficili: 1181, token per domanda 7384, dopo la prima giusta 30.4%, in catene mai giuste 16.9%; coda per domanda della prova 663
```

Con $\nu = 5000$ il tetto più basso rende di più della politica senza tetto
(2.925 contro 1.837), perché rinunciare alle domande difficili costa meno che
risolverle; con $\nu = 20000$ vale l’opposto (15.735 contro 13.144). La
politica che si ferma alla prima soluzione giusta pareggia con il tetto più
basso a $\nu = 5000$ (2.927 contro 2.925) e supera di 1.090 quella senza tetto
a $\nu = 20000$. Quei 1.090 token per domanda sono la coda. In proporzione pesa
di più sulle facili, dove è il 69,4% dei token contro il 30,4% delle difficili;
in token pesa di più sulle difficili, che danno 663 di quei 1.090 pur essendo
meno di un terzo delle domande, perché le loro catene sono lunghe. Sulle
difficili un altro 16,9% dei token sta in catene che non arrivano mai, e
nessuna regola di arresto lo recupera senza sapere in anticipo come finiranno.
Il tetto non distingue la coda dalla catena lunga che serve, e la politica che
le distingue richiede un verificatore. Ciò che serve è un modello che sappia da
sé quando si è fermato nel posto giusto, e il primo passo è misurare quanto gli
manchi.

## Dopo la prima risposta giusta

Chen e colleghi misurano lo spreco su due modelli ragionanti reali,
QwQ-32B-Preview e DeepSeek-R1 {cite}`chen2024overthinking`, e trovano tre
regolarità. Quando la catena contiene una soluzione giusta, in oltre il 92% dei
casi è già la prima. I modelli scrivono più soluzioni sulle domande facili che
sulle difficili: sul MATH500, cinquecento problemi di matematica da gara divisi
in cinque livelli di difficoltà, QwQ-32B-Preview ne scrive in media 3,7 sui
livelli 1 e 2 e 3,0 sui livelli 4 e 5, benché i token crescano con la
difficoltà. E le soluzioni successive
ripetono spesso una strategia già usata. Da qui nasce la misura più semplice:
quanta parte dei token precede la prima soluzione giusta.

`````{tab} Elementare

Il conto di una corsa si divide in due: gli scatti fino al primo arrivo
giusto e quelli dopo. Nella corsa dei 2 più 3 la meta è raggiunta al 39°
scatto e il tassametro si ferma al 901°. L’efficienza della corsa è la quota
di scatti che precedono il primo arrivo giusto: 39 su 901, il 4,3%. Una corsa
in cui il tassista non si ferma mai all’indirizzo giusto vale zero, per lunga
che sia stata, perché non c’è un arrivo da cui contare.

Su quattro corse l’efficienza si calcola così. Quella dei 2 più 3 vale 4,3%.
Una corsa breve con tre arrivi giusti, da 250 scatti circa l’uno, vale 33,3%,
perché il primo arrivo giusto viene dopo un terzo del conto. Una corsa lunga in
cui il tassista sbaglia civico, rifà il giro e arriva al secondo tentativo vale
68,2%: il giro dopo il civico sbagliato sta dentro il conto utile, perché si
conta fino al primo arrivo *giusto* e non fino al primo arrivo. L’ultima,
lunga, non arriva mai, e vale zero. La media è 26,5%, mentre tre corse su
quattro, il 75%, sono arrivate. Se il tassista si fermasse sempre all’arrivo
giusto ogni corsa arrivata varrebbe 100%, e la media sarebbe 75%. Il divario
fra le due cifre, 48,5 punti percentuali, è la parte del conto che il
tassametro ha fatto scattare dopo l’arrivo.

Chi guida questo conto non lo può fare. Sa di essere al civico giusto solo se
qualcuno glielo dice, e il giro serve proprio a scoprirlo. Lo fa chi guarda la
corsa a cose fatte, con l’indirizzo in mano, e può anche contare quante delle
strade provate erano nuove: due giri per la stessa via, il secondo non scopre
niente.

`````

`````{tab} Superiore

Per ciascuna delle $N$ catene siano $T_i$ i token scritti, $\hat{T}_i$ quelli
fino alla fine della prima soluzione giusta ($\hat{T}_i = T_i$ se nessuna lo è)
e $\mathbb{1}_i$ l’indicatore che la catena contenga una soluzione giusta.
L’**efficienza sul risultato** di Chen e colleghi {cite}`chen2024overthinking` è

$$
E_{\text{ris}} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}_i\,\frac{\hat{T}_i}{T_i},
$$

e vale al più l’accuratezza $\frac{1}{N}\sum_i \mathbb{1}_i$, con uguaglianza
quando ogni catena si ferma alla prima soluzione giusta. Il divario
$\frac{1}{N}\sum_i \mathbb{1}_i\,(1 - \hat{T}_i/T_i)$ è la quota di token
scritta dopo la prima risposta giusta, pesata per catena. Un secondo indice,
l’efficienza sul processo, conta la quota di token che stanno in soluzioni con
una strategia non ancora usata; gli autori raggruppano le strategie con un
altro modello, e per questo indice non conta se le soluzioni siano giuste. Solo
il primo indice richiede la risposta di riferimento, per sapere dove cade la
prima soluzione giusta; tutti e due però si calcolano sulla catena già finita:
sono misure fatte a posteriori, e non una regola di arresto.

`````

Il programma applica la definizione a quattro catene. Della catena del 2 più 3
vengono dall’articolo soltanto il 39 e il 901; le altre dodici lunghezze, e le
altre tre catene, sono inventate.

```python
# Una catena è una lista di soluzioni (token, giusta?). L'efficienza sul risultato conta, per ogni catena
# con almeno una soluzione giusta, la quota di token scritti fino alla prima soluzione giusta.
def efficienza(catena):
    totale = sum(t for t, _ in catena)
    if not any(g for _, g in catena):
        return 0.0                                    # nessuna soluzione giusta: la catena non contribuisce
    scritti = 0
    for t, g in catena:
        scritti += t
        if g:
            return scritti / totale

catene = {
    "2 + 3 (13 soluzioni, 901 token)": [(39, True)] + [(72, True)] * 10 + [(71, True)] * 2,
    "domanda breve, 3 soluzioni":       [(250, True), (240, True), (260, True)],
    "domanda lunga, sbaglia e rimedia": [(3000, False), (2800, True), (2700, True)],
    "domanda lunga, mai giusta":        [(4000, False), (3500, False)],
}
assert sum(t for t, _ in catene["2 + 3 (13 soluzioni, 901 token)"]) == 901   # le lunghezze dopo la prima sono inventate

for nome, c in catene.items():
    print(f"{nome:34s} token {sum(t for t, _ in c):5d}  efficienza {efficienza(c):6.1%}")
accuratezza = sum(any(g for _, g in c) for c in catene.values()) / len(catene)
media = sum(efficienza(c) for c in catene.values()) / len(catene)
print(f"accuratezza {accuratezza:.1%}, efficienza sul risultato {media:.1%}")
```

```text
2 + 3 (13 soluzioni, 901 token)    token   901  efficienza   4.3%
domanda breve, 3 soluzioni         token   750  efficienza  33.3%
domanda lunga, sbaglia e rimedia   token  8500  efficienza  68.2%
domanda lunga, mai giusta          token  7500  efficienza   0.0%
accuratezza 75.0%, efficienza sul risultato 26.5%
```

Misurare lo spreco non lo toglie. Chen e colleghi lo attaccano addestrando il
modello sui testi che scrive lui stesso. Per ogni domanda gli fanno scrivere
dieci catene, tengono le giuste e gliene fanno imitare una breve: con un
fine-tuning supervisionato su quella, o con un’ottimizzazione delle preferenze
(DPO, SimPO e simili) che la preferisce alla più lunga. La breve può essere la
più corta fra le giuste, oppure la più corta fra le catene tagliate alla prima
soluzione giusta, o alla seconda per lasciare un po’ di rilettura. Il taglio
alla prima è il più efficiente: nelle loro statistiche 1,1 soluzioni e 681
token per catena, contro 2,5 e 1.051 per la più corta. Gli autori però non lo
scelgono. Poiché quasi sempre la prima soluzione è già giusta, un modello
addestrato soltanto su catene tagliate lì rischia di smettere di rileggersi,
cioè di tornare a comportarsi come un modello linguistico convenzionale. Sul
MATH500 il taglio alla prima porta QwQ-32B-Preview al 91,0% con 1.016 token,
quello alla seconda al 92,8% con 1.331, contro il 93,0% e i 2.408 token del
modello di partenza: il taglio alla seconda toglie quindi il 45% circa dei
token, per due decimi di punto.

Il nome *overthinking* ha un altro significato nel capitolo sull’harness, nel
{doc}`conto di un compito </Harness/il-conto>`, dove Cuadron e colleghi lo
usano per un agente che ragiona invece di agire e di leggere la risposta
dell’ambiente {cite}`cuadron2025overthinking`. Qui indica soltanto la lunghezza
oltre il necessario su una domanda che ha una risposta sola. I due difetti sono
diversi. Nel lavoro sugli agenti un modello giudice assegna a ogni traiettoria
un punteggio di *overthinking*, e lo stesso modello, quando gli si concede più
ragionamento, ha punteggi più bassi; qui invece è proprio la quantità di token
a essere eccessiva.

## Premiare la catena corta

Un tetto taglia dal di fuori, e addestrare sulle catene brevi agisce sui testi.
Si può agire anche sulla ricompensa: durante il rinforzo con ricompense
verificabili si toglie un po’ di valore alle risposte giuste che sono lunghe,
perché il modello impari da sé a fermarsi. Il rinforzo ha già un termine di
lunghezza, la penalità graduale di DAPO della sezione sul {doc}`rinforzo con
ricompense verificabili </Ragionamento/rinforzo-verificabile>`, ma serve a un
altro scopo: punisce le risposte che si avvicinano al massimo consentito, e non
distingue fra due risposte giuste che finiscono ben prima. Qui la penalità
riguarda tutte le giuste. Kimi k1.5 {cite}`kimi2025k15` somma alla ricompensa
sul risultato un premio che dipende dalla lunghezza rispetto alle altre
risposte che il rinforzo campiona per la stessa domanda (il gruppo, come nel
GRPO, che k1.5 però non usa); Arora e Zanette {cite}`arora2025training` la
moltiplicano per un fattore che scende con la lunghezza. In entrambi i casi la
lunghezza si confronta con quella delle altre risposte alla stessa domanda, e
non con una soglia fissa.

`````{tab} Elementare

Otto tassisti ricevono la stessa chiamata e partono insieme. Sei arrivano
all’indirizzo giusto, con 220, 260, 310, 340, 900 e 1.500 scatti; due no, uno
dopo 140 scatti e uno dopo 2.600. Per ora il compenso guarda soltanto l’arrivo:
un punto a chi arriva, zero a chi no. Le sei corse riuscite pagano uguale, e
chi gira cinque volte l’isolato guadagna quanto chi si ferma subito. A spingere
ogni tassista, cioè a fargli ripetere o abbandonare il suo modo di guidare, è
lo scarto fra il suo compenso e la media dei compensi degli altri sette: +0,29
per chi arriva, −0,86 per chi no.

La compagnia allora toglie una quota di compenso a chi gira troppo. Per ogni
corsa riuscita guarda quanto è lunga rispetto alle altre corse riuscite sulla
stessa chiamata, e toglie fino al 20% del compenso: poco a chi è sotto la
media, di più a chi è sopra, e a tutti almeno un po’, così anche il più veloce
perde qualcosa. Il tassista da 220 scatti prende 0,937 e quello da 1.500 prende
0,825; chi non arriva prende zero, per breve che sia stata la sua corsa.
L’ordine è sempre lo stesso: arrivato presto, arrivato tardi, non arrivato. Lo
scarto dalla media degli altri va da +0,30 per la corsa più breve a +0,17 per
la più lunga, mentre i due che non arrivano salgono a −0,77, perché gli altri
adesso guadagnano un po’ meno. Ora anche fra chi è arrivato qualcuno viene
spinto più di un altro, e i tassisti imparano a preferire il percorso diretto.

Il confronto è con chi ha avuto la stessa chiamata. Con mille scatti il compenso
è 0,821 se il gruppo ne fa in media 417, e 0,965 se ne fa in media 2.667: mille
scatti sono molti su un indirizzo vicino e pochi su uno lontano. La compagnia
non deve conoscere la lunghezza giusta di ogni corsa, la ricava dagli altri
tassisti. Ma proprio per questo il traguardo si sposta: quando tutti accorciano,
la media scende, e mille scatti diventano molti anche sulla chiamata lontana.

Un’altra compagnia segue un’altra strada: a chi arriva paga un punto più un
premio, da +0,25 al più breve degli otto a −0,25 al più lungo, e a chi non
arriva toglie la parte negativa del premio, se ha girato a lungo (il tassista
da 2.600 scatti che non arriva prende −0,25, quello da 140 prende zero). Se il
premio pesa troppo, il sistema si ribalta. Se il più lento degli otto è fra
quelli arrivati e il più veloce no, con un peso sei volte maggiore (premio da
+1,5 a −1,5) il più lento prende 1 − 1,5 = −0,5, sotto lo zero di chi non è
arrivato affatto. [Il compenso per l’arrivo deve restare più alto della multa
per il giro]{.pt-matita}, o i tassisti imparano a non arrivare.

`````

`````{tab} Superiore

Sia $T(y)$ il numero di token di una risposta $y$ alla domanda $x$ e
$\mathbb{1}[R(x,y)]$ la ricompensa verificabile. Arora e Zanette
{cite}`arora2025training` la moltiplicano per un fattore che scende con la
lunghezza,

$$
r(x,y) = \mathbb{1}[R(x,y)]\,\bigl(1 - \alpha\,\mathrm{sig}(z)\bigr),
\qquad z = \frac{T(y) - \bar{T}_x}{S_x},
$$

dove $\alpha \in [0,1)$ è il peso della penalità, $\mathrm{sig}(z) =
1/(1+e^{-z})$, e $\bar{T}_x$ e $S_x$ sono la media e la deviazione standard
delle lunghezze delle sole risposte giuste a $x$, stimate sul gruppo (con una
sola risposta giusta, o con lunghezze tutte uguali, $S_x = 0$, e senza risposte
giuste manca anche la media: in questi casi $z$ non è definito, e
l’implementazione deve decidere che cosa fare). Il fattore sta in $(1-\alpha,
1)$: una risposta giusta vale sempre più di una sbagliata, qualunque sia la sua
lunghezza, e fra le giuste vale di più la più breve rispetto al solito per $x$.
Con $\alpha = 0$ si torna alla ricompensa verificabile.

Gli autori ottimizzano questa ricompensa con il PPO e stimano il vantaggio come
RLOO, $\hat{A}_i = r_i - \frac{1}{G-1}\sum_{j \ne i} r_j$, cioè sottraendo a
$r_i$ la media delle altre ricompense del gruppo, senza dividere per la
deviazione standard. La divisione del GRPO qui farebbe danno: in un gruppo di
sole risposte giuste $r_i - \mu_G$ e $\sigma_G$ sono entrambi proporzionali ad
$\alpha$, quindi il vantaggio normalizzato non dipende più dal peso, e gli
autori osservano che l’accorciamento che ne segue è troppo forte e
l’accuratezza cala bruscamente {cite}`arora2025training`. La stessa divisione,
con un voto sul formato al posto della penalità, rende ininfluente il peso del
voto nei gruppi tutti giusti o tutti sbagliati: è il caso della ricompensa a
più addendi nel {doc}`rinforzo con ricompense verificabili
</Ragionamento/rinforzo-verificabile>`.

Kimi k1.5 {cite}`kimi2025k15` somma invece un termine, con un peso $w$. Dette
$T_{\text{corta}}$ e $T_{\text{lunga}}$ la più corta e la più lunga fra le $G$
risposte, il premio di lunghezza è

$$
b_i = \frac{1}{2} - \frac{T_i - T_{\text{corta}}}{T_{\text{lunga}} - T_{\text{corta}}}
$$

per una risposta giusta e $\min(0, b_i)$ per una sbagliata (e zero per tutte se
le lunghezze coincidono), e la ricompensa è $r_i + w\,b_i$, dove $r_i$ è adesso
la sola parte verificabile, 1 per una risposta giusta e 0 per una sbagliata.
Una giusta vale almeno $1 - w/2$ e una sbagliata al più $0$: l’ordine fra le
due classi regge soltanto se $w < 2$. Gli autori applicano la penalità dopo una
fase iniziale senza, perché all’inizio rallenta l’addestramento.

In entrambi la dose è relativa al gruppo e non a una soglia: $\bar{T}_x$, $S_x$,
$T_{\text{corta}}$ e $T_{\text{lunga}}$ vengono dalle risposte campionate dal
modello che si sta addestrando, e quando questo accorcia il riferimento scende
con lui.

`````

Il programma calcola le tre ricompense su un gruppo di otto risposte e il
vantaggio RLOO di ciascuna. Il peso della penalità moltiplicativa è
$\alpha = 0{,}2$, cioè al più il 20% della ricompensa, e quello del premio di
Kimi è $w = 0{,}5$, cioè un premio da +0,25 a −0,25. Poi prova i due pesi sul
caso in cui l’ordine è più a rischio, con la risposta più lunga del gruppo
giusta e la più corta sbagliata, e confronta i due vantaggi su un gruppo di
sole risposte giuste.

```python
import numpy as np

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def moltiplicativa(lung, giusta, alfa):
    """r = 1{giusta} (1 - alfa sigmoide(z)), con z la lunghezza standardizzata fra le sole risposte giuste."""
    z = (lung - lung[giusta].mean()) / lung[giusta].std()
    return giusta * (1 - alfa * sigmoide(z))

def minmax(lung, giusta, peso):
    """r = 1{giusta} + peso * premio: la lunghezza è normalizzata fra la risposta più corta e la più lunga."""
    lam = 0.5 - (lung - lung.min()) / (lung.max() - lung.min())
    return giusta + peso * np.where(giusta, lam, np.minimum(0, lam))

def vantaggio(r):
    """RLOO: ogni ricompensa meno la media delle altre del gruppo, senza dividere per la deviazione standard."""
    return r - (r.sum() - r) / (len(r) - 1)

# Otto risposte allo stesso problema: sei giuste (da 220 a 1500 token) e due sbagliate (140 e 2600).
lung = np.array([220, 260, 310, 340, 900, 1500, 140, 2600], float)
giusta = np.array([1, 1, 1, 1, 1, 1, 0, 0], bool)
r0 = giusta.astype(float)
r1 = moltiplicativa(lung, giusta, 0.2)
r2 = minmax(lung, giusta, 0.5)
print("token  giusta  r solo  r molt.  r min-max  vantaggio solo  vantaggio molt.")
for i in range(8):
    print(f"{lung[i]:5.0f}  {int(giusta[i]):6d}  {r0[i]:6.2f}  {r1[i]:7.3f}  {r2[i]:9.3f}  {vantaggio(r0)[i]:14.2f}  {vantaggio(r1)[i]:15.2f}")

# La stessa lunghezza assoluta, 1000 token, fra risposte giuste che in media ne scrivono 300 o 3000.
for nome, centro in (("facile", 300), ("difficile", 3000)):
    l = np.array([centro * f for f in (0.6, 0.8, 1.0, 1.2, 1.4)] + [1000.0])
    r = moltiplicativa(l, np.ones(6, bool), 0.2)
    print(f"problema {nome}: una risposta giusta da 1000 token (media del gruppo {l.mean():.0f}) ha r = {r[-1]:.3f}")

# Il caso peggiore per l'ordine: la risposta più lunga del gruppo (2600) è giusta e la più corta (140) è sbagliata.
giusta = np.array([1, 1, 1, 1, 1, 0, 0, 1], bool)
for alfa in (0.2, 0.9):
    r = moltiplicativa(lung, giusta, alfa)
    print(f"moltiplicativa, alfa={alfa}: giusta più lunga {r[7]:.3f}, sbagliata migliore {r[~giusta].max():.3f}")
for peso in (0.5, 3.0):
    r = minmax(lung, giusta, peso)
    print(f"min-max, peso={peso}: giusta più lunga {r[7]:.3f}, sbagliata migliore {r[~giusta].max():.3f}")

# Sei risposte tutte giuste: il vantaggio del GRPO, diviso per la deviazione standard, non dipende più da alfa.
for alfa in (0.01, 0.2, 0.9):
    r = moltiplicativa(lung[:6], np.ones(6, bool), alfa)
    print(f"alfa={alfa}: GRPO {np.round((r - r.mean()) / r.std(), 2)}, RLOO {np.round(vantaggio(r), 3)}")
```

```text
token  giusta  r solo  r molt.  r min-max  vantaggio solo  vantaggio molt.
  220       1    1.00    0.937      1.234            0.29             0.30
  260       1    1.00    0.934      1.226            0.29             0.29
  310       1    1.00    0.929      1.215            0.29             0.29
  340       1    1.00    0.926      1.209            0.29             0.28
  900       1    1.00    0.868      1.096            0.29             0.22
 1500       1    1.00    0.825      0.974            0.29             0.17
  140       0    0.00    0.000      0.000           -0.86            -0.77
 2600       0    0.00    0.000     -0.250           -0.86            -0.77
problema facile: una risposta giusta da 1000 token (media del gruppo 417) ha r = 0.821
problema difficile: una risposta giusta da 1000 token (media del gruppo 2667) ha r = 0.965
moltiplicativa, alfa=0.2: giusta più lunga 0.821, sbagliata migliore 0.000
moltiplicativa, alfa=0.9: giusta più lunga 0.194, sbagliata migliore 0.000
min-max, peso=0.5: giusta più lunga 0.750, sbagliata migliore 0.000
min-max, peso=3.0: giusta più lunga -0.500, sbagliata migliore 0.000
alfa=0.01: GRPO [ 0.81  0.73  0.61  0.54 -0.84 -1.86], RLOO [ 0.002  0.002  0.002  0.001 -0.002 -0.005]
alfa=0.2: GRPO [ 0.81  0.73  0.61  0.54 -0.84 -1.86], RLOO [ 0.041  0.037  0.031  0.027 -0.042 -0.094]
alfa=0.9: GRPO [ 0.81  0.73  0.61  0.54 -0.84 -1.86], RLOO [ 0.185  0.165  0.139  0.123 -0.191 -0.422]
```

Con la moltiplicativa l’ordine regge per ogni $\alpha < 1$, anche a $0{,}9$,
dove la giusta più lunga vale 0,194 e resta sopra lo zero della sbagliata. Con
il premio sommato regge a $w = 0{,}5$, e a $w = 3$ la giusta più lunga scende a
$-0{,}5$, sotto la sbagliata: il modello avrebbe interesse a non arrivare. Sul
gruppo di sole giuste il vantaggio del GRPO è identico per $\alpha$ da 0,01 a
0,9, mentre quello RLOO cresce con il peso.

Quanto la dose segua la difficoltà lo misurano Arora e Zanette su un modello
da 7 miliardi di parametri, a sua volta addestrato a imitare le catene di R1.
Con $\alpha = 0{,}2$ i token calano dell’83% sui problemi
di aritmetica del GSM8K e del 27% su quelli di gara dell’AIME 2024, dove
l’accuratezza scende di 4 punti. Gli autori attribuiscono la differenza alla
maggiore dispersione relativa delle lunghezze sulle domande facili, cioè al
fatto che lì i modelli sprecano di più, e la misurano. Trovano anche che, con
$\alpha = 0$, la lunghezza scende già se l’implementazione divide la perdita di
ogni risposta per la sua lunghezza, e non scende se non lo fa: la dose dipende
anche da dettagli del rinforzo come le {doc}`distorsioni di lunghezza
</Ragionamento/rinforzo-verificabile>`.

## Insegnare le catene a un modello piccolo

Una catena corta costa meno token, e un modello piccolo costa meno per token:
la distillazione agisce su questo secondo fattore. La sezione su {doc}`un
modello piccolo che imita </Efficienza/un-modello-piccolo-che-imita>` descrive
lo studente che impara dalle probabilità del maestro. Con i modelli ragionanti
lo studente impara soprattutto dai testi: un maestro usato attraverso un’API
restituisce il testo, e al più le probabilità di pochi token; confrontare due
distribuzioni richiede lo stesso vocabolario; e conservarne una per ogni
posizione di catene lunghe migliaia di token occupa molto più del testo. Quando
le probabilità ci sono, si usano: i modelli piccoli di Qwen3, dopo una fase sui
testi del maestro, scrivono risposte proprie e, token per token, avvicinano le
proprie distribuzioni a quelle del maestro {cite}`yang2025qwen3`.

Nella distillazione sui testi il maestro scrive le catene, e lo studente le
impara con la perdita di previsione del token successivo. Il rapporto su
DeepSeek-R1 aggiunge un filtro sulla correttezza: un verificatore tiene soltanto
le catene che finiscono con la risposta giusta (il campionamento a rifiuto, come
lo chiama il rapporto), e non è sempre un controllo a regole, perché per una
parte dei dati è un altro modello, DeepSeek-V3, che confronta la risposta con
quella di riferimento. Il rapporto applica il procedimento a sei modelli più
piccoli delle famiglie Qwen e Llama, con circa 800.000 esempi, di cui circa
600.000 di ragionamento, e con la sola fase supervisionata, senza rinforzo
{cite}`guo2025deepseek`.

Il lavoro su s1 arriva a un modello ragionante partendo da mille esempi, e non
applica il filtro sulla correttezza: tiene anche le catene sbagliate, perché
vuole insegnare il procedimento più che la risposta, e solo il 53,6% dei mille
esempi finisce con la risposta giusta {cite}`muennighoff2025s1`. In tutti e due
i casi la dose di ragionamento dello studente è quella che i dati gli mostrano.

`````{tab} Elementare

Il maestro risolve ogni esercizio otto volte sul foglio di brutta, e in fondo a
ogni foglio scrive la risposta. In questa scuola un correttore con il libro
delle soluzioni tiene soltanto i fogli che finiscono con la risposta giusta. Lo
studente li ricopia, e quello che ricopia è anche la lunghezza dei fogli. Su
3.000 esercizi i fogli sono 24.000, e 22.323 finiscono con la risposta giusta.
Se lo studente li ricopia tutti, sono 59,6 milioni di righe, e il 45,2% viene
dopo la prima risposta giusta: sono i ricontrolli del maestro. Se per ogni
esercizio ricopia solo il foglio più corto fra i giusti, sono 3.000 fogli e 5,1
milioni di righe, il 21,4% dopo la prima risposta giusta. Se taglia ogni foglio
giusto alla prima risposta giusta e poi ricopia il più corto, il totale scende
a 3,4 milioni, in media 210 righe sui facili e 3.352 sui difficili. Ogni riga
ricopiata pesa quanto le altre, e nel primo quaderno quasi metà delle righe
sono ricontrolli.

Il quaderno si può anche scegliere per difficoltà. Chi tiene soltanto gli
esercizi difficili, come fa s1 togliendo quelli che due modelli già disponibili
sanno risolvere, ottiene 867 fogli da 3.352 righe in media, e nemmeno un
esercizio facile: nel quaderno non c’è un solo esempio di come si risponde a
una domanda da due righe. Se poi lo studente è delle medie e il maestro un
olimpionico, lo perdono sia i fogli lunghissimi sia il modo di ragionare
dell’olimpionico, troppo lontano dal suo: fino a tre miliardi di parametri si
impara meglio da catene più brevi o dai fogli di un maestro meno forte, e
meglio ancora da un quaderno che li mescola a quelli dell’olimpionico
{cite}`li2025small`.

Resta l’«aspetta, ricontrollo» che il maestro scrive in fondo. Lo studente lo
copia come lo trova, e copiarlo non basta a saper ricontrollare: se non
riconosce quando un passaggio è sbagliato, ogni ricontrollo è un giro
dell’isolato che non scopre niente. [Lo studente copia la forma del
ragionamento, e la capacità di giudicarlo la deve avere per conto
suo]{.pt-matita}.

E copiando, lo studente si avvicina al maestro. Per andare oltre deve
esercitarsi da sé, con un correttore, e costa molto di più.

`````

`````{tab} Superiore

Sia $\pi_{\text{m}}$ il modello grande, il maestro, e $\pi_\theta$ lo studente.
Per ogni domanda $x$ il maestro scrive $K$ catene $y \sim \pi_{\text{m}}(\cdot
\mid x)$, e le coppie $(x,y)$ formano l’insieme $\mathcal{D}$. Con il filtro
sulla correttezza il verificatore $R(x,y)$ della sezione sui
{doc}`verificatori </Ragionamento/verificatori>` lo riduce a
$\mathcal{D} = \{(x,y) : R(x,y)\ \text{vera}\}$, come un best-of-$K$ che tiene
tutte le risposte approvate invece di una. Lo studente minimizza

$$
\mathcal{L}(\theta) = -\,\mathbb{E}_{(x,y)\sim\mathcal{D}}
\Big[\sum_{t=1}^{T(y)} \log \pi_\theta(y_t \mid x, y_{<t})\Big],
$$

con $y_{<t}$ i token precedenti di $y$. La perdita somma $T(y)$ termini per
ogni esempio, quindi ogni token della catena pesa uguale (vale anche per una
media sui token del lotto): una coda di ricontrolli pesa nella perdita quanto
la soluzione, e la sua quota è $\sum_i (T_i - \hat{T}_i)\big/\sum_i T_i$
sull’insieme $\mathcal{D}$, con $\hat{T}_i$ i token fino alla fine della prima
soluzione giusta. Se invece l’implementazione divide per $T(y)$ esempio per
esempio, come fa la media sui token con un solo esempio per passo, ogni catena
pesa uguale e la quota diventa la media delle quote $(T_i - \hat{T}_i)/T_i$.
Non è la distillazione con le probabilità del maestro della sezione
sull’imitazione, che confronta intere distribuzioni: qui lo studente vede
soltanto i token campionati.

Il criterio con cui si costruisce $\mathcal{D}$ fissa quindi la dose che lo
studente imita: tutte le giuste, la più corta fra le giuste per ogni domanda,
o la più corta fra le giuste tagliate alla prima soluzione giusta, come nella
selezione di Chen e colleghi {cite}`chen2024overthinking`. Un filtro per
difficoltà, come quello di s1K, che scarta le domande risolte da due modelli
già disponibili, toglie dai dati ogni domanda facile; lo stesso lavoro osserva
che i 59.000 esempi di partenza non migliorano sensibilmente il risultato dei
mille scelti {cite}`muennighoff2025s1`. Per uno studente molto piccolo contano
anche la lunghezza delle catene e la taglia del maestro: fino a tre miliardi di
parametri le catene brevi, o scritte da un maestro più piccolo, insegnano
meglio delle catene lunghe di un maestro grande, e mescolare i due tipi fa
meglio di ciascuno da solo {cite}`li2025small`.

Il limite è doppio. Lo studente imita una distribuzione di testi, non una
procedura: una rilettura copiata senza saper riconoscere gli errori è il caso
$\eta = \omega$ della sezione sullo {doc}`spendere il calcolo
</Ragionamento/spendere-il-calcolo>`, in cui il dubbio arriva con la stessa
probabilità sui passaggi giusti e su quelli sbagliati, e rileggere non cambia
l’accuratezza. E la distillazione porta lo studente verso il maestro: il
rapporto su R1 confronta, sullo stesso modello di base da 32 miliardi di
parametri, oltre diecimila passi di rinforzo con la distillazione dal modello
grande, e il distillato fa molto meglio. Ne concludono che distillare è
economico ed efficace, che il rinforzo su un modello piccolo richiede un
calcolo enorme, e che per andare oltre i confini attuali potrebbero servire
modelli di base più forti e un rinforzo più grande {cite}`guo2025deepseek`.

`````

Il programma fa scrivere otto catene per ciascuna di tremila domande, con le
stesse ipotesi della prova dei tetti, e costruisce cinque insiemi di
distillazione, uno per criterio. Per ciascuno stampa gli esempi, i token per
esempio e in totale, la quota di token dopo la prima soluzione giusta e i token
per esempio sulle domande facili e sulle difficili.

```python
import random

random.seed(5)
N, K = 3000, 8                              # domande, e catene scritte dal maestro per ciascuna
QUOTA_FACILI = 0.7

def catena(facile, t_min):
    """Come nella prova dei tetti: una lista di soluzioni (token, giusta?)."""
    n = random.randint(2, 5) if facile else random.randint(1, 3)
    sol = []
    for k in range(n):
        giusta = random.random() < ((0.95 if facile else 0.5) if k == 0 else 0.7)
        sol.append((int(t_min * random.uniform(0.8, 1.2)), giusta))
    return sol

def token(c):
    return sum(t for t, _ in c)

def giusta(c):
    return any(g for _, g in c)

def fino_alla_prima_giusta(c):
    out = []
    for s in c:
        out.append(s)
        if s[1]:
            return out
    return out

facili = [random.random() < QUOTA_FACILI for _ in range(N)]
t_min = [random.randint(100, 400) if f else random.randint(1500, 6000) for f in facili]   # token che la domanda richiede
catene = [[catena(f, t) for _ in range(K)] for f, t in zip(facili, t_min)]

con_giuste = [(f, [c for c in cs if giusta(c)]) for f, cs in zip(facili, catene)]
criteri = {
    "tutte le catene giuste": [(f, c) for f, gs in con_giuste for c in gs],
    "la più corta fra le giuste": [(f, min(gs, key=token)) for f, gs in con_giuste if gs],
    "tagliate alla prima giusta, la più corta": [(f, min((fino_alla_prima_giusta(c) for c in gs), key=token)) for f, gs in con_giuste if gs],
}
criteri["come la precedente, solo difficili"] = [(f, c) for f, c in criteri["tagliate alla prima giusta, la più corta"] if not f]
criteri["tutte le giuste entro 2048 token"] = [(f, c) for f, c in criteri["tutte le catene giuste"] if token(c) <= 2048]   # lunghezza massima di addestramento

print(f"{'criterio':42s} {'esempi':>6s} {'token/es.':>9s} {'Mtoken':>7s} {'coda':>6s} {'facili':>7s} {'difficili':>9s}")
for nome, ins in criteri.items():
    def media(sel):
        v = [token(c) for f, c in ins if f == sel]
        return f"{sum(v) / len(v):.0f}" if v else "nessuno"
    tot = sum(token(c) for _, c in ins)
    coda = 1 - sum(token(fino_alla_prima_giusta(c)) for _, c in ins) / tot       # quota dei token dopo la prima giusta
    print(f"{nome:42s} {len(ins):6d} {tot / len(ins):9.0f} {tot / 1e6:7.1f} {coda:6.1%} {media(True):>7s} {media(False):>9s}")
```

```text
criterio                                   esempi token/es.  Mtoken   coda  facili difficili
tutte le catene giuste                      22323      2670    59.6  45.2%     871      8380
la più corta fra le giuste                   3000      1690     5.1  21.4%     498      4621
tagliate alla prima giusta, la più corta     3000      1118     3.4   0.0%     210      3352
come la precedente, solo difficili            867      3352     2.9   0.0% nessuno      3352
tutte le giuste entro 2048 token            17064       874    14.9  68.6%     867      1714
```

La sola scelta del criterio cambia di più di diciassette volte i token da
imparare (59,6 milioni contro 3,4) e, con le sole domande difficili, fa
sparire dai dati quelle facili. La dose dello studente si decide quindi nei
dati, oltre che nella ricompensa. In tutti i criteri, poi, il filtro sulla
correttezza tiene delle 24.000 catene del maestro le 22.323 giuste, e con quel
filtro lo studente non vede mai che cosa faccia il maestro quando sbaglia.

C’è anche un criterio che nessuno sceglie per la qualità: l’addestramento ha
una lunghezza massima di sequenza, e le catene che la superano si scartano o si
troncano. Scartarle toglie soprattutto le domande difficili: entro 2.048 token
restano 17.064 catene, delle difficili sopravvivono solo le più brevi (1.714
token in media, contro 8.380), e la coda sale al 68,6%, perché a pesare sono
ora le facili con i loro ricontrolli. Troncarle toglie la fine, cioè la
risposta, e lo studente impara a non fermarsi: in s1, addestrare con sequenze
da 4.096 token, che tagliano il 74% degli esempi, invece che con sequenze che
non ne tagliano nessuno, porta i token di ragionamento sull’AIME 2024 da 6.984
a 20.721 per risposta e l’accuratezza dal 50% al 30%
{cite}`muennighoff2025s1`.

## Chi decide quanto pensare

La ricompensa e la distillazione fissano una dose dentro il modello. Chi lo
usa, però, ha richieste
che valgono quanto una risposta da due righe o quanto un’ora di lavoro, e vuole
decidere caso per caso. Qwen3 {cite}`yang2025qwen3` mette in un solo modello una
modalità con ragionamento e una senza, scelte da un segno nella richiesta, e un
tetto ai token di ragionamento. L1 {cite}`aggarwal2025l1` insegna al modello a
rispettare la lunghezza che la richiesta stessa gli chiede. E la dose giusta non
è «il più possibile»: Wu e colleghi {cite}`wu2025more` trovano che
l’accuratezza segue di solito una curva a U rovesciata rispetto alla lunghezza
della catena.

`````{tab} Elementare

Il cliente sale e dice dove va, e può aggiungere tre cose. La prima è «corsa
veloce» o «corsa accurata»: un solo tassista sa fare tutte e due, e a seconda
di un segno nella richiesta cerca la strada con il tassametro acceso oppure dà
subito l’indirizzo che ha in mente. La seconda è un
limite: «non più di duemila scatti». Quando il tassametro lo raggiunge, il
tassista si ferma dove si trova, dice «visto il tempo che mi hai dato, ti porto
fin qui con quello che so» e dà l’indirizzo che ha in mente. È il tetto di
prima, e taglia la corsa a metà strada.

La terza è un numero: «fai la corsa in quattrocento scatti». Un tassista
addestrato a questo non viene fermato dal tassametro, pianifica la corsa per
quella lunghezza. Durante l’addestramento, oltre al compenso per l’arrivo,
perdeva qualcosa per ogni scatto di distanza dal numero chiesto. Se il cliente
dice «al massimo quattrocento», chi arriva proprio a quattrocento prende metà
del compenso, chi resta sotto prende di più, tanto più quanto più resta sotto,
fino al compenso pieno, e chi sfora perde un po’ alla volta il resto: una corsa
arrivata con qualche scatto in più vale ancora più di una non arrivata, finché
lo sforamento non diventa grande.

Quante tappe convengano non lo decide il cliente a caso. Più la meta è lontana,
più tappe servono, perché ciascuna resti semplice; oltre un certo numero, però,
ogni tappa in più è un’altra occasione di sbagliare strada, e la corsa
peggiora. Quel numero cresce con la distanza e scende con l’esperienza del
tassista. Per decidere, il cliente rifà il conto di prima: quanto vale
arrivare, e quanto scatta il tassametro per ogni tappa in più.

`````

`````{tab} Superiore

Qwen3 unisce i due modi con un fine-tuning supervisionato su dati con e senza
ragionamento, distinti da un segno nella richiesta (`/think` e `/no_think`), e
con un blocco di ragionamento vuoto nel secondo caso {cite}`yang2025qwen3`. Il
budget di ragionamento si ottiene a valle: quando i token di ragionamento
raggiungono la soglia scelta dall’utente si interrompe la generazione e si
inserisce una frase fissa che chiude il ragionamento, e il modello risponde con
ciò che ha. Gli autori osservano che questa capacità non è addestrata in modo
esplicito, ma emerge dalla fusione dei due modi. È il tetto $L_{\max}$ con cui
si confrontano le politiche di arresto, nella forma del budget forcing di s1.

L1 {cite}`aggarwal2025l1` addestra il modello, con il GRPO, a rispettare una
lunghezza $n_{\text{rich}}$ scritta nella richiesta («Think for $n$ tokens»).
Nella variante esatta la ricompensa è
$r = \mathbb{1}[R(x,y)] - \gamma\,|n_{\text{rich}} - n_y|$, con $n_y$ la
lunghezza prodotta e $\gamma$ il peso dello scarto, per token ($0{,}0003$
nell’articolo); nella variante con massimo è

$$
r = \mathbb{1}[R(x,y)]\;\mathrm{clip}\bigl(\gamma\,(n_{\text{rich}} - n_y) + \delta,\ 0,\ 1\bigr),
\qquad \delta = 0{,}5.
$$

Per una risposta giusta vale 1 fino a $n_y = n_{\text{rich}} -
(1-\delta)/\gamma$, scende in linea retta, vale $\delta$ esattamente al limite
e si annulla a $n_y = n_{\text{rich}} + \delta/\gamma$. Gli autori la
descrivono come una penalità graduale oltre il limite invece di un taglio
netto, ma con $\delta = 0{,}5$ la rampa è centrata sul limite: la ricompensa
piena chiede di restare $(1-\delta)/\gamma$ token sotto, e $\delta$ fa sì che
una risposta giusta con un piccolo sforamento valga ancora più di una
sbagliata. L’articolo non dichiara $\gamma$ per questa variante: con lo
$0{,}0003$ della variante esatta sarebbe $(1-\delta)/\gamma \approx 1.667$
token, e con un limite più basso la ricompensa piena non si raggiungerebbe con
nessuna lunghezza. Con il tetto è un programma a fermare la catena da fuori;
qui è il modello a rispettare la lunghezza richiesta, perché ha imparato a
farlo come parte del compito.

Wu e colleghi {cite}`wu2025more` mostrano, con esperimenti controllati e un
modello teorico, che l’accuratezza segue di solito una curva a U rovesciata
rispetto al numero di passi della catena. La lunghezza ottima cresce con la
difficoltà del compito e decresce con la capacità del modello, e nei loro
esperimenti il rinforzo porta i modelli verso catene più corte man mano che
migliorano; nel rinforzo di k1.5, invece, la lunghezza delle risposte cresce
durante l’addestramento {cite}`kimi2025k15`. A chi usa il modello resta il
conto $U(\phi) = \nu\,s(\phi) - q\,\mathbb{E}[T_\phi]$ delle politiche di
arresto, con $L_{\max}$ o $n_{\text{rich}}$ al posto di $\phi$.

`````

Dentro un agente, dove il ragionamento si ripete a ogni passo, la stessa scelta
si ripresenta a ogni chiamata, e se ne occupa, nel capitolo sull’harness, il
{doc}`conto di un compito </Harness/il-conto>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il conto di un ragionamento scatta a ogni token, anche dopo la risposta
  giusta. Nella prova, sulle domande facili il 69,4% dei token viene dopo la
  prima risposta giusta, sulle difficili il 30,4%, e un tetto uguale per tutti
  taglia con lo stesso colpo il giro inutile e la corsa lunga.
- Un modello può imparare a fermarsi. Se la ricompensa toglie una quota alle
  corse riuscite e lunghe, confrontandole con le altre sulla stessa chiamata,
  l’ordine resta arrivato presto, arrivato tardi, non arrivato. Se invece somma
  un premio alla brevità, il premio deve restare più piccolo del compenso
  dell’arrivo: oltre, conviene non arrivare.
- Lo studente copia anche la lunghezza. La scelta dei fogli da ricopiare porta
  le righe da 59,6 a 3,4 milioni, un quaderno di soli esercizi difficili non
  dice come si risponde a uno facile, e copiare un «aspetta, ricontrollo» non
  vuol dire saper ricontrollare. Per andare oltre il maestro, lo studente deve
  esercitarsi da sé.
- La dose si può dire alla partenza: corsa veloce o accurata, un limite, un
  numero di scatti. Oltre un certo punto più tappe peggiorano la corsa, e quel
  punto sale con la difficoltà.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La dose è la scelta di una politica di arresto $\phi$ che massimizza $U(\phi)
  = \nu\,s(\phi) - q\,\mathbb{E}[T_\phi]$. Il tetto $L_{\max}$ agisce sulla
  posizione e non sul contenuto: con $\nu = 5000$ conviene quello più basso,
  con $\nu = 20000$ nessuno. Fermarsi alla prima soluzione giusta pareggia il
  tetto più basso con $\nu = 5000$ e supera la politica senza tetto con $\nu =
  20000$, ma richiede il verificatore esatto.
- L’efficienza sul risultato $E_{\text{ris}} = \frac{1}{N}\sum_i
  \mathbb{1}_i\,\hat{T}_i/T_i$ vale al più l’accuratezza ed è una misura a
  posteriori, che richiede la risposta di riferimento.
- La ricompensa $\mathbb{1}[R(x,y)](1 - \alpha\,\mathrm{sig}(z))$, con $z$ la
  lunghezza standardizzata fra le giuste alla stessa $x$, tiene l’ordine fra
  giuste e sbagliate per $\alpha < 1$, con il vantaggio RLOO: dividerlo per
  $\sigma_G$ toglie l’effetto del peso. La forma additiva di Kimi,
  $r_i + w\,b_i$, tiene l’ordine per $w < 2$. In entrambe la dose è relativa
  al gruppo e si sposta con il modello.
- La perdita di distillazione pesa ogni token allo stesso modo, coda di
  ricontrolli compresa: il criterio con cui si scelgono i dati fissa la dose
  imitata, un filtro per difficoltà toglie le domande facili, e copiare una
  rilettura senza saper riconoscere gli errori è il caso $\eta = \omega$, in
  cui il dubbio arriva con la stessa probabilità sui passaggi giusti e su
  quelli sbagliati. Per andare oltre il maestro, secondo il rapporto su R1,
  potrebbero servire modelli di base più forti e un rinforzo più grande.
- Chi usa il modello può fissare la dose: il segno `/think` o `/no_think` e il
  tetto di Qwen3, la lunghezza chiesta di L1 con la ricompensa
  $\mathbb{1}[R(x,y)] - \gamma\,|n_{\text{rich}} - n_y|$ oppure con $\delta$ e
  un clip, che al limite vale $\delta$, sotto il limite sale in linea retta
  fino a 1 e oltre il limite scende fino a 0. L’accuratezza è di solito massima
  a una certa lunghezza, che cresce con la difficoltà e decresce con la
  capacità del modello.
```
`````

Accorciare, distillare e tagliare una catena cambia il testo che il modello
scrive, e quel testo si legge come la spiegazione di ciò che il modello ha
fatto. Se lo sia davvero, o se una catena breve e ordinata possa raccontare
altro da ciò che accade dentro il modello, lo chiedono le {doc}`catene fedeli
</Ragionamento/catene-fedeli>`.

